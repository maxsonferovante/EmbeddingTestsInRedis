# Motor de Busca Semântica de Poesias (LangChain4j + Redis)

Este projeto é uma Prova de Conceito (PoC) de uma arquitetura de busca vetorial (*Vector Search*) focada em Processamento de Linguagem Natural (PLN). A aplicação processa arquivos PDF (obras literárias), gera representações matemáticas do texto utilizando um modelo de IA local (ONNX) e indexa esses dados em um banco de dados vetorial (Redis) para realizar buscas baseadas no significado semântico, e não apenas em correspondência exata de palavras-chave.

## 1. Fundamentação Teórica e Implementação Prática

### 1.1. O que são Embeddings?

Em Inteligência Artificial, um *Embedding* é uma técnica de redução de dimensionalidade que converte dados não estruturados (como texto, imagens ou áudio) em arrays densos de números reais (vetores). Modelos de linguagem são treinados para que textos com significados ou contextos semelhantes sejam mapeados para coordenadas próximas dentro desse espaço matemático.

**Na Prática (O Código):**
O projeto utiliza o modelo `multilingual-e5-small`. Diferente de buscas lexicais (como o algoritmo BM25, que conta a frequência de palavras), o modelo E5 consegue entender que "oceano" e "mar" estão semanticamente ligados. 

```java
// Inicialização da inferência local via ONNX Runtime
this.embeddingModel = new OnnxEmbeddingModel(
        Paths.get("src/main/resources/models/multilingual-e5-small.onnx"),
        Paths.get("src/main/resources/models/tokenizer.json"),
        PoolingMode.MEAN
);
```
O E5-small gera vetores em um espaço de 384 dimensões. Além disso, a família de modelos E5 exige um particionamento assimétrico de intenção, requerendo os prefixos `passage:` para os dados indexados e `query:` para as perguntas, otimizando o agrupamento no espaço vetorial.

### 1.2. Espaços Vetoriais e Métrica de Distância
Uma vez que os textos são convertidos em vetores bidimensionais, o banco de dados (Redis) precisa calcular a distância entre o vetor da pergunta do usuário e todos os vetores armazenados. A métrica padrão utilizada em buscas semânticas é a **Similaridade de Cosseno** (*Cosine Similarity*), que mede o ângulo entre dois vetores, independentemente de suas magnitudes:

$$ \text{similarity}(A, B) = \frac{A \cdot B}{\|A\| \|B\|} = \frac{\sum_{i=1}^{n} A_i B_i}{\sqrt{\sum_{i=1}^{n} A_i^2} \sqrt{\sum_{i=1}^{n} B_i^2}} $$

Quanto mais próximo de 1 o resultado, mais semanticamente similares são os textos. O LangChain4j abstrai esse cálculo pesado, delegando-o ao motor do Redis (*RediSearch*).

### 1.2.1 Imagine a pergunta: "Qual o significado do poema Tabacaria?"

O Algoritmo BM25 (Lexical): Vai varrer a base de dados em milissegundos procurando a palavra exata "Tabacaria". Se achar um chunk com essa palavra, ele ganha uma nota altíssima. Mas o BM25 não sabe o que é "significado".

O Algoritmo Vetorial (Semântico): Vai procurar vetores que falem sobre "explicações", "análises", "filosofia", e coisas relacionadas ao conceito da pergunta.

A Fusão (RRF): O Redis pega o Top 10 do BM25 e o Top 10 Vetorial. O resultado que estiver alto nas duas listas vai para o topo absoluto (Rank 1).

### 1.3. A Técnica de *Chunking* (Segmentação)
Modelos de linguagem possuem um limite de "janela de contexto" (limite de tokens que podem processar por vez). Passar um livro inteiro para o modelo de embedding geraria um vetor muito diluído e impreciso. Para resolver isso, utilizamos a técnica de *Chunking*.

**Na Prática (O Código):**
A classe `PoemProcessor` implementa um particionamento recursivo (*Recursive Character Text Splitting*) com *Overlap* (sobreposição).
```java
this.splitter = DocumentSplitters.recursive(1000, 200);
```
*   **Tamanho (1000 caracteres):** Garante que a "densidade semântica" do vetor seja focada em uma estrofe ou pensamento específico.
*   **Overlap (200 caracteres):** Previne a perda de contexto (*context boundary loss*). Se um conceito literário for cortado exatamente no meio de uma frase, os 200 caracteres de sobreposição garantem que o início do próximo bloco carregue o final do bloco anterior, preservando o encadeamento de ideias.

## 2. Pré-requisitos e Configuração de Ambiente

Para executar este projeto, os seguintes componentes são necessários:

1.  **JDK 17+** e uma ferramenta de *build* (Maven ou Gradle).
2.  **Redis Stack:** A imagem padrão do Redis não suporta operações vetoriais. É obrigatório utilizar o Redis com os módulos `RediSearch` e `RedisJSON` ativados.
    ```bash
    docker run -d --name redis-vector -p 6379:6379 redis/redis-stack:latest
    ```
3.  **Modelo ONNX Local:** Os pesos do modelo de inteligência artificial devem ser baixados e alocados fisicamente no diretório de recursos da aplicação.
    *   **Fonte:** [HuggingFace - multilingual-e5-small (ONNX)](https://huggingface.co/Xenova/multilingual-e5-small/tree/main/onnx)
    *   **Diretório Alvo:** `src/main/resources/models/`
    *   **Arquivos Necessários:** `model.onnx` (renomeado para `multilingual-e5-small.onnx`) e o `tokenizer.json`.
4.  **Massa de Dados:** Inserir arquivos em formato `.pdf` no diretório especificado na classe principal (`src/main/resources/arquivos_pessoa`).

## 3. Fluxo de Execução (*Pipeline*)

A classe `Main` atua como orquestradora do fluxo de dados (*ETL* e *Retrieval*):

1.  **Extract (`PdfLoader`):** A varredura de sistema de arquivos via NIO.2 (`Files.walk`) descobre PDFs recursivamente e a biblioteca `PDFBox` extrai as cadeias de texto bruto para a memória (DTO `RawDocument`).
2.  **Transform (`PoemProcessor`):** O texto bruto é convertido em estruturas de `Document` do LangChain4j, segmentado respeitando os limites de caracteres estipulados.
3.  **Load (`VectorStoreService`):** Os blocos de texto recebem o prefixo mandatório (`passage:`). Uma *parallel stream* utiliza a CPU multithread para executar a inferência matemática do modelo E5 e despachar os embeddings via protocolo TCP para a indexação no Redis.
4.  **Retrieve (`SearchTester`):** Simula consultas reais. O texto de entrada recebe o prefixo (`query:`), é convertido em um vetor representativo de busca e comparado com os vetores do banco, retornando os resultados mais próximos baseados na similaridade semântica.


