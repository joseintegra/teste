import os
import textwrap
from pypdf import PdfReader
from docx import Document
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import hashlib  # Para gerar hashes de arquivo

# Carrega as variáveis de ambiente (ainda útil se você tiver outras configs no .env)
load_dotenv()

# --- 1. Configurações do RAG Processor ---
EMBEDDING_MODEL_LOCAL = "neuralmind/bert-base-portuguese-cased"

CHROMADB_PATH = "./chroma_db_rag"
CHROMADB_COLLECTION_NAME = "livia_rag_knowledge_bert_independent"
DOCUMENT_KNOWLEDGE_DIR = "./documentos_rag"

CHUNK_SIZE = 500
OVERLAP_SIZE = 100

RAG_SIMILARITY_THRESHOLD = 0.60
RAG_TOP_K_CHUNKS = 2

# --- Variáveis Globais para o ChromaDB e Modelo de Embedding ---
_chroma_client = None
_chroma_collection = None
_bert_embedding_model = None


# --- 2. Funções Auxiliares de Processamento de Texto e Arquivos ---

def clean_text(text: str) -> str:
    """Realiza uma limpeza básica no texto extraído."""
    text = text.replace('\n', ' ').replace('\r', ' ').replace('\t', ' ')
    text = ' '.join(text.split())
    return text


def chunk_text_with_overlap(text: str, chunk_size: int, overlap_size: int, metadata_base: dict) -> list[dict]:
    """Divide o texto em chunks com sobreposição, adicionando metadados."""
    chunks_data = []
    if not text.strip():
        return []

    current_pos = 0
    chunk_index = 0
    total_len = len(text)

    while current_pos < total_len:
        end_pos = min(current_pos + chunk_size, total_len)
        chunk_content = text[current_pos:end_pos].strip()

        if not chunk_content:
            break

        chunk_metadata = metadata_base.copy()
        chunk_metadata["chunk_index"] = chunk_index
        if "page_number" not in chunk_metadata:
            chunk_metadata["page_number"] = "N/A"

        chunks_data.append({
            "content": chunk_content,
            "metadata": chunk_metadata
        })

        current_pos += chunk_size - overlap_size
        if current_pos < 0:
            current_pos = 0

        chunk_index += 1
        if end_pos == total_len:
            break
    return chunks_data


def get_file_hash(filepath: str) -> str:
    """Calcula o hash MD5 de um arquivo."""
    hasher = hashlib.md5()
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


# --- Funções de Extração Específicas por Tipo de Arquivo ---

def process_pdf_for_rag(pdf_filepath: str, chunk_size: int, overlap_size: int, file_hash: str) -> list[dict]:
    """Processa um arquivo PDF, extraindo texto, limpando e chunking."""
    print(f"Processando PDF: {pdf_filepath}")
    all_chunks_data = []
    document_name = os.path.basename(pdf_filepath)
    source_path = os.path.abspath(pdf_filepath)

    try:
        reader = PdfReader(pdf_filepath)
        num_pages = len(reader.pages)
        for page_num in range(num_pages):
            page = reader.pages[page_num]
            page_text = page.extract_text()
            cleaned_page_text = clean_text(page_text)
            metadata_base = {
                "source": source_path,
                "document_name": document_name,
                "file_type": "pdf",
                "data_type": "text",
                "page_number": page_num + 1,
                "file_hash": file_hash
            }
            page_chunks_data = chunk_text_with_overlap(
                cleaned_page_text, chunk_size, overlap_size, metadata_base
            )
            all_chunks_data.extend(page_chunks_data)
    except Exception as e:
        print(f"Erro ao ler PDF '{pdf_filepath}': {e}")
    return all_chunks_data


def _extract_text_from_docx_for_processing(filepath: str) -> str:
    """Extrai texto de arquivos DOCX."""
    print(f"Processando DOCX: {filepath}")
    full_text_parts = []
    try:
        document = Document(filepath)
        for paragraph in document.paragraphs:
            if paragraph.text.strip():
                full_text_parts.append(paragraph.text)
        for table in document.tables:
            for row in table.rows:
                row_text = []
                for cell in row.cells:
                    cell_text = " ".join([p.text for p in cell.paragraphs if p.text.strip()])
                    if cell_text:
                        row_text.append(cell_text)
                if row_text:
                    full_text_parts.append(" | ".join(row_text))
    except Exception as e:
        print(f"Erro ao processar DOCX '{filepath}': {e}")
    return "\n".join(full_text_parts)


def _extract_text_from_txt_for_processing(filepath: str) -> str:
    """Extrai texto de arquivos TXT."""
    print(f"Processando TXT: {filepath}")
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        print(f"Erro ao processar TXT '{filepath}': {e}")
        return ""


# --- 3. Inicialização do ChromaDB e Modelo de Embedding ---

def _initialize_rag_components():
    """Inicializa o modelo de embedding e o cliente ChromaDB (chamado uma única vez)."""
    global _chroma_client, _chroma_collection, _bert_embedding_model

    if _chroma_client is None:
        print("[RAG Processor] Inicializando componentes do RAG...")

        try:
            _bert_embedding_model = SentenceTransformer(EMBEDDING_MODEL_LOCAL)
            print(f"[RAG Processor] Modelo de embedding '{EMBEDDING_MODEL_LOCAL}' carregado.")

            class BertEmbeddingFunction(embedding_functions.EmbeddingFunction):
                def __init__(self):
                    super().__init__()

                def __call__(self, texts):
                    return _bert_embedding_model.encode(texts).tolist()

            _bert_ef = BertEmbeddingFunction()
        except Exception as e:
            raise RuntimeError(f"Erro ao carregar o modelo de embedding '{EMBEDDING_MODEL_LOCAL}': {e}")

        _chroma_client = chromadb.PersistentClient(path=CHROMADB_PATH)

        _chroma_collection = _chroma_client.get_or_create_collection(
            name=CHROMADB_COLLECTION_NAME,
            embedding_function=_bert_ef,
            metadata={"hnsw:space": "cosine"}
        )

        print(
            f"[RAG Processor] ChromaDB inicializado. Coleção '{CHROMADB_COLLECTION_NAME}' com {_chroma_collection.count()} documentos.")
    else:
        print("[RAG Processor] Componentes já inicializados.")


# --- 4. Funções de Ingestão e Atualização de Documentos ---

def _ingest_single_document(filepath: str, file_hash: str, collection: chromadb.Collection, chunk_size: int,
                            overlap_size: int):
    """Função auxiliar para ingestão de um único documento no ChromaDB."""
    file_extension = os.path.splitext(filepath)[1].lower()
    processed_chunks_data = []
    document_name = os.path.basename(filepath)

    try:
        if file_extension == '.pdf':
            processed_chunks_data = process_pdf_for_rag(filepath, chunk_size, overlap_size, file_hash)
        elif file_extension == '.docx':
            extracted_text = _extract_text_from_docx_for_processing(filepath)
            cleaned_text = clean_text(extracted_text)
            metadata_base = {
                "source": os.path.abspath(filepath),
                "document_name": document_name,
                "file_type": "docx",
                "data_type": "text",
                "file_hash": file_hash
            }
            processed_chunks_data = chunk_text_with_overlap(cleaned_text, chunk_size, overlap_size, metadata_base)
        elif file_extension == '.txt':
            extracted_text = _extract_text_from_txt_for_processing(filepath)
            cleaned_text = clean_text(extracted_text)
            metadata_base = {
                "source": os.path.abspath(filepath),
                "document_name": document_name,
                "file_type": "txt",
                "data_type": "text",
                "file_hash": file_hash
            }
            processed_chunks_data = chunk_text_with_overlap(cleaned_text, chunk_size, overlap_size, metadata_base)

        if not processed_chunks_data:
            print(f"Aviso: Nenhum chunk processado de '{document_name}'. Pulando ingestão.")
            return

        documents_to_add = [item['content'] for item in processed_chunks_data]
        ids_to_add = [
            f"{document_name}_{item['metadata']['chunk_index']}_{item['metadata'].get('page_number', '')}_{file_hash[:8]}"
            for item in processed_chunks_data]
        metadatas_to_add = [item['metadata'] for item in processed_chunks_data]

        collection.add(
            documents=documents_to_add,
            ids=ids_to_add,
            metadatas=metadatas_to_add
        )
        print(f"    {len(processed_chunks_data)} chunks adicionados do '{document_name}' ao ChromaDB.")

    except Exception as e:
        print(f"Erro ao processar ou adicionar '{document_name}': {e}.")


def update_rag_documents(directory_path: str, collection: chromadb.Collection, chunk_size: int, overlap_size: int):
    """
    Atualiza a coleção do ChromaDB, adicionando novos documentos e
    reindexando documentos modificados.
    """
    if not os.path.exists(directory_path):
        os.makedirs(directory_path)
        print(f"Diretório '{directory_path}' criado. Coloque os documentos e rode novamente.")
        return

    document_files_in_dir = {}
    for f in os.listdir(directory_path):
        full_file_path = os.path.join(directory_path, f)
        if os.path.isfile(full_file_path) and full_file_path.lower().endswith(('.pdf', '.docx', '.txt')):
            document_files_in_dir[os.path.abspath(full_file_path)] = get_file_hash(full_file_path)

    print(f"Verificando {len(document_files_in_dir)} documentos na pasta '{directory_path}'.")

    indexed_sources_and_hashes = {}
    # Busca todos os metadados para saber o que já está indexado
    all_indexed_chunks = collection.get(limit=collection.count(), include=['metadatas'])

    for meta in all_indexed_chunks.get('metadatas', []):
        source_path = meta.get('source')
        file_hash = meta.get('file_hash')
        if source_path and file_hash:
            indexed_sources_and_hashes[source_path] = file_hash

    for file_path, current_hash in document_files_in_dir.items():
        if file_path not in indexed_sources_and_hashes:
            print(f"--> Novo documento detectado: {os.path.basename(file_path)}. Indexando...")
            _ingest_single_document(file_path, current_hash, collection, chunk_size, overlap_size)
        elif indexed_sources_and_hashes[file_path] != current_hash:
            print(f"--> Documento modificado detectado: {os.path.basename(file_path)}. Reindexando...")
            collection.delete(where={"source": file_path})
            print(f"    Chunks antigos de {os.path.basename(file_path)} removidos.")
            _ingest_single_document(file_path, current_hash, collection, chunk_size, overlap_size)
        else:
            print(f"--> Documento inalterado: {os.path.basename(file_path)}. Ignorando.")


# --- 5. Função Principal de Retrieval (Busca de Contexto) ---

def get_rag_context(user_query: str) -> tuple[str | None, list[str]]:
    """
    Busca contexto relevante para a query do usuário e retorna o texto e as fontes.
    Este é o ponto final do rag_processor; a geração da resposta ocorrerá em outro fluxo.
    """
    _initialize_rag_components()  # Garante que os componentes estão prontos
    print(f"[RAG Processor] Buscando contexto para: '{user_query}'")

    # Gera o embedding da query usando o modelo BERTimbau local
    query_embedding = _bert_embedding_model.encode(user_query).tolist()

    results = _chroma_collection.query(
        query_embeddings=[query_embedding],
        n_results=RAG_TOP_K_CHUNKS,
        include=['documents', 'distances', 'metadatas']
    )

    retrieved_chunks = results['documents'][0]
    retrieved_distances = results['distances'][0]
    retrieved_metadatas = results['metadatas'][0]

    if not retrieved_chunks:
        print("Nenhum chunk relevante encontrado.")
        return None, []

    best_similarity_score = 1 - retrieved_distances[0]
    best_similarity_score = max(0, best_similarity_score)

    print(f"Melhor similaridade: {best_similarity_score:.4f}")

    if best_similarity_score < RAG_SIMILARITY_THRESHOLD:
        print("Contexto não relevante o suficiente (abaixo do threshold).")
        return None, []

    sources = set()
    context_parts = []
    for i, chunk in enumerate(retrieved_chunks):
        source_info = retrieved_metadatas[i].get("source", "N/A")
        sources.add(source_info)
        context_parts.append(chunk)
        page_info = retrieved_metadatas[i].get("page_number", "N/A")
        print(f"Chunk {i + 1} (Fonte: {os.path.basename(source_info)}, Página: {page_info}): {chunk[:100]}...")

    context = "\n".join(context_parts)
    return context, list(sources)


# --- 6. Execução Principal do Script (Bloco de Teste/Modo Index) ---
if __name__ == "__main__":
    import sys

    # Cria a pasta de documentos se não existir
    if not os.path.exists(DOCUMENT_KNOWLEDGE_DIR):
        os.makedirs(DOCUMENT_KNOWLEDGE_DIR)
        print(
            f"Pasta '{DOCUMENT_KNOWLEDGE_DIR}' criada. Por favor, coloque os arquivos de conhecimento (PDF, DOCX, TXT) nela.")
        exit()

    # Modo de indexação: se --index for passado, inicializa e ATUALIZA os documentos
    if "--index" in sys.argv:
        print("[RAG Processor] Modo de indexação/atualização ativado.")
        _initialize_rag_components()  # Garante que ChromaDB e modelo de embedding estão prontos
        # Chama a função de atualização inteligente
        update_rag_documents(DOCUMENT_KNOWLEDGE_DIR, _chroma_collection, CHUNK_SIZE, OVERLAP_SIZE)
        print("[RAG Processor] Indexação/atualização concluída.")
        exit()

    # Modo de teste do Retrieval (padrão se não for --index)
    print("Modo de teste do Retrieval iniciado. Digite 'sair' para encerrar.")
    print(f"Usando modelo de embedding: {EMBEDDING_MODEL_LOCAL}")

    # Garante que os componentes RAG (ChromaDB e modelo de embedding) estejam inicializados
    _initialize_rag_components()

    try:
        while True:
            query = input("\nSua pergunta para testar o Retrieval (digite 'sair' para encerrar): ")
            if query.lower() == 'sair':
                break

            # A chamada para get_rag_context() AQUI está correta porque a função já foi definida acima.
            context, sources = get_rag_context(query)

            if context:
                print("\n--- CONTEXTO RECUPERADO (PRONTO PARA SER ENVIADO PARA UM LLM EXTERNO) ---")
                print(context)
                print("--- FIM CONTEXTO ---")
                if sources:
                    print("\nFontes consultadas:")
                    print([os.path.basename(s) for s in sources])
            else:
                print("Nenhum contexto encontrado ou relevante o suficiente.")

    except RuntimeError as re:
        print(f"Erro de inicialização: {re}")
    except Exception as e:
        print(f"Erro inesperado: {e}")


        async def process_query(query: str):
            # Simulação da busca de contexto
            retrieved_context = ""
            sources = []

            # Aqui está o ponto crucial. Vamos adicionar um log para ver o que a busca retorna.
            # Adicione a linha abaixo:
            print(f"DEBUG RAG: A busca por '{query}' retornou o contexto: {retrieved_context} e as fontes: {sources}")

            # ...
            # O restante do seu código
            return retrieved_context, sources


async def process_query(query: str):
    # Simulação da busca de contexto
    retrieved_context = ""
    sources = []

    # Aqui está o ponto crucial. Vamos adicionar um log para ver o que a busca retorna.
    # Adicione a linha abaixo:
    print(f"DEBUG RAG: A busca por '{query}' retornou o contexto: {retrieved_context} e as fontes: {sources}")

    # ...
    # O restante do seu código
    return retrieved_context, sources