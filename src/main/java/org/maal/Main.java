package org.maal;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.document.DocumentSplitter;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.OnnxEmbeddingModel;
import dev.langchain4j.model.embedding.onnx.PoolingMode;
import dev.langchain4j.store.embedding.EmbeddingMatch;
import dev.langchain4j.store.embedding.EmbeddingSearchRequest;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.redis.RedisEmbeddingStore;
import org.apache.pdfbox.Loader;
import org.apache.pdfbox.pdmodel.PDDocument;
import org.apache.pdfbox.text.PDFTextStripper;

import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.logging.Logger;
import java.util.stream.Stream;

public class Main {
    private static final Logger logger = Logger.getLogger(Main.class.getName());

    public static void main(String[] args) {
        logger.info("Starting application...");
        String pdfDirectory = "src/main/resources/arquivos_pessoa"; // Diretório contendo os PDFs dos poemas

        // 1. Inicialização de Serviços (Dependency Injection manual)
        VectorStoreService vectorStoreService = new VectorStoreService();
        PdfLoader pdfLoader = new PdfLoader();
        PoemProcessor poemProcessor = new PoemProcessor(
                1000, // Tamanho máximo de cada segmento em caracteres
                200   // Sobreposição entre segmentos para manter o contexto
        );
        SearchTester searchTester = new SearchTester(vectorStoreService);

        // 2. Extração (I/O)
        List<RawDocument> rawDocuments = pdfLoader.loadFromDirectory(pdfDirectory);

        if (!rawDocuments.isEmpty()) {
            // 3. Transformação (Regras de Negócio e Chunking)
            List<TextSegment> segments = poemProcessor.process(rawDocuments);

            // 4. Carga (Embeddings e Redis)
            vectorStoreService.storeSegments(segments);
        }

        // 5. Testes Híbridos
        searchTester.runTestBattery();

        logger.info("Application finished.");
    }
}

// ============================================================================
// DTO para carregar o texto bruto e a identificação do arquivo
// ============================================================================
class RawDocument {
    private final String fileName;
    private final String content;

    public RawDocument(String fileName, String content) {
        this.fileName = fileName;
        this.content = content;
    }

    public String getFileName() { return fileName; }
    public String getContent() { return content; }
}

// ============================================================================
// Serviço de Leitura de Arquivos (Responsabilidade: I/O e Parsing de PDF)
// ============================================================================
class PdfLoader {
    private static final Logger logger = Logger.getLogger(PdfLoader.class.getName());

    public List<RawDocument> loadFromDirectory(String directoryPath) {
        List<RawDocument> rawDocuments = new ArrayList<>();
        Path dirPath = Paths.get(directoryPath);

        if (!Files.exists(dirPath) || !Files.isDirectory(dirPath)) {
            logger.warning("PDF directory " + directoryPath + " does not exist or is not a directory");
            return rawDocuments;
        }

        try (Stream<Path> paths = Files.walk(dirPath)) {
            List<Path> pdfFiles = paths
                    .filter(Files::isRegularFile)
                    .filter(p -> p.toString().toLowerCase().endsWith(".pdf"))
                    .toList();

            logger.info("Found " + pdfFiles.size() + " PDF files recursively...");

            for (Path pdfPath : pdfFiles) {
                File file = pdfPath.toFile();
                logger.info("Processing PDF: " + file.getPath() + " (Name extracted: " + file.getName() + ")");
                try {
                    PDDocument pdfDoc = Loader.loadPDF(file);
                    PDFTextStripper stripper = new PDFTextStripper();
                    String text = stripper.getText(pdfDoc);
                    pdfDoc.close();

                    rawDocuments.add(new RawDocument(file.getName(), text));
                } catch (IOException e) {
                    logger.severe("Error processing file " + file.getName() + ": " + e.getMessage());
                }
            }
        } catch (IOException e) {
            logger.severe("Error walking the directory tree: " + e.getMessage());
        }

        return rawDocuments;
    }
}

// ============================================================================
// Serviço de Processamento Textual (Responsabilidade: Chunking)
// ============================================================================
class PoemProcessor {
    private static final Logger logger = Logger.getLogger(PoemProcessor.class.getName());
    private final DocumentSplitter splitter;

    public PoemProcessor(
            int maxSegmentSizeInChars, int maxOverlapSizeInChars
    ) {
        validateChunkingParameters(maxSegmentSizeInChars, maxOverlapSizeInChars);
        this.splitter = DocumentSplitters.recursive(maxSegmentSizeInChars, maxOverlapSizeInChars);
    }

    private void validateChunkingParameters(int maxSegmentSizeInChars, int maxOverlapSizeInChars) {
        if (maxSegmentSizeInChars < 0) {
            throw new IllegalArgumentException("Chunk size must be greater than 0.");
        }
        if (maxOverlapSizeInChars < 0) {
            throw new IllegalArgumentException("Chunk overlap cannot be negative.");
        }
        if (maxOverlapSizeInChars >= maxSegmentSizeInChars) {
            throw new IllegalArgumentException("Chunk overlap must be less than chunk size.");
        }
    }

    public List<TextSegment> process(List<RawDocument> rawDocuments) {
        List<TextSegment> allSegments = new ArrayList<>();

        for (RawDocument rawDoc : rawDocuments) {
            Document documentWithText = Document.from(rawDoc.getContent());
            List<TextSegment> documentSegments = splitter.split(documentWithText);
            for (TextSegment chunk : documentSegments) {
                String textoPassage = "passage: " + chunk.text();
                allSegments.add(TextSegment.from(textoPassage));
            }
            logger.info("Extracted " + documentSegments.size() + " segments from " + rawDoc.getFileName());
        }
        return allSegments;
    }
}

// ============================================================================
// Serviço de Infraestrutura de Vetores (Responsabilidade: Redis e E5 Local)
// ============================================================================
class VectorStoreService {
    private static final Logger logger = Logger.getLogger(VectorStoreService.class.getName());
    private final EmbeddingStore<TextSegment> embeddingStore;
    private final EmbeddingModel embeddingModel;

    public VectorStoreService() {
        this.embeddingStore = RedisEmbeddingStore.builder()
                .host("localhost")
                .port(6379)
                .dimension(384)
                .indexName("poemas_hibrido_idx")
                .build();

        this.embeddingModel = new OnnxEmbeddingModel(
                Paths.get("src/main/resources/models/multilingual-e5-small.onnx"),
                Paths.get("src/main/resources/models/tokenizer.json"),
                PoolingMode.MEAN
        );
    }

    public void storeSegments(List<TextSegment> segments) {
        if (segments.isEmpty()) return;

        int cores = Runtime.getRuntime().availableProcessors();
        logger.info("Utilizando paralelismo com " + cores + " threads para processamento CPU-bound.");
        logger.info("Adding " + segments.size() + " segments to embedding store...");

        segments.parallelStream().forEach(segment -> {
            Embedding embedding = embeddingModel.embed(segment).content();
            embeddingStore.add(embedding, segment);
        });

        logger.info("Embeddings added successfully.");
    }

    public List<EmbeddingMatch<TextSegment>> searchHybrid(String query, int maxResults) {
        // O modelo E5 EXIGE o prefixo "query: " para que a matemática dos vetores funcione perfeitamente
        String e5Query = "query: " + query;
        Embedding queryEmbedding = embeddingModel.embed(e5Query).content();

        // Fazemos a busca puramente Semântica (Vector Search), que com o E5
        EmbeddingSearchRequest request = EmbeddingSearchRequest.builder()
                .queryEmbedding(queryEmbedding)
                .maxResults(maxResults)
                .build();

        return embeddingStore.search(request).matches();
    }
}

// ============================================================================
// Serviço de Teste e Apresentação (Responsabilidade: UI de console)
// ============================================================================
class SearchTester {
    private static final Logger logger = Logger.getLogger(SearchTester.class.getName());
    private final VectorStoreService vectorStoreService;

    public SearchTester(VectorStoreService vectorStoreService) {
        this.vectorStoreService = vectorStoreService;
    }

    public void runTestBattery() {
        logger.info("Iniciando testes de busca híbrida (Semântica + Lexical)...");

        List<String> testQueries = Arrays.asList(
                // 1. Testes de Busca Literal e Correspondência Exata
                "Qual poema começa com a frase 'Não sou nada. Nunca serei nada.'?",
                "Onde está escrito que 'O poeta é um fingidor'?",
                "Complete o verso: Tudo vale a pena se...",
                "Quem é o Guardador de Rebanhos?",

                // 2. Testes de Busca Semântica (Conceitos e Metáforas)
                "Como o autor descreve a passagem do tempo e a nostalgia da infância?"
                // "O que o poeta sente em relação à cidade de Lisboa e ao tédio do cotidiano?",
                // "Quais poemas falam sobre a aceitação da morte e do destino?",
                // "De que forma o mar e as viagens de navio são representados na obra?",
                // "O que o autor prefere: pensar ou apenas sentir a natureza?",

                // 3. Testes de Nuances e Heterônimos
                // "Quais textos mostram uma fascinação pelas máquinas, pelo barulho e pela modernidade?",
                // "Como a natureza, as árvores e os rios são vistos de forma simples e sem filosofia?",
                // "Quais trechos falam sobre os heróis históricos de Portugal e o mito do Rei Sebastião?"
        );

        for (String query : testQueries) {
            System.out.println("\n==================================================");
            System.out.println("PERGUNTA: " + query);
            System.out.println("==================================================");

            List<EmbeddingMatch<TextSegment>> matches = vectorStoreService.searchHybrid(query, 3);

            if (!matches.isEmpty()) {
                for (int i = 0; i < matches.size(); i++) {
                    EmbeddingMatch<TextSegment> match = matches.get(i);
                    System.out.printf("[ Rank %d | Score: %.4f ]\n", i + 1, match.score());
                    String textoLimpo = match.embedded().text().replace("passage: ", "");
                    System.out.println(textoLimpo);
                    System.out.println("--------------------------------------------------");
                }
            } else {
                System.out.println("Nenhum resultado encontrado.");
            }
        }
    }
}