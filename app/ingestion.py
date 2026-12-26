import os
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"  # HuggingFace 国内镜像

CHROMA_DIR = "./chroma_db"
EMBED_MODEL = "BAAI/bge-small-zh-v1.5"


def load_single_file(path: str):
    """根据后缀选择对应的 Loader 读取文档"""
    if path.endswith(".pdf"):
        return PyPDFLoader(path).load()
    if path.endswith(".docx"):
        return Docx2txtLoader(path).load()
    if path.endswith(".txt"):
        return TextLoader(path, encoding="utf-8").load()
    raise ValueError(f"暂不支持的文件格式: {path}")


def load_all_documents(docs_dir: str = "./data/docs"):
    """读取目录下所有支持格式的文档"""
    all_docs = []
    for filename in os.listdir(docs_dir):
        full_path = os.path.join(docs_dir, filename)
        if os.path.isfile(full_path) and filename.endswith((".pdf", ".docx", ".txt")):
            docs = load_single_file(full_path)
            for d in docs:
                d.metadata["source_file"] = filename
            all_docs.extend(docs)
    return all_docs


def split_documents(docs, chunk_size=300, chunk_overlap=50):
    """针对中文优化的递归切分"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    )
    return splitter.split_documents(docs)


def get_embedding():
    """加载中文向量模型（CPU 可跑）"""
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def build_vectorstore(docs_dir: str = "./data/docs"):
    """加载 -> 切分 -> 向量化 -> 持久化到 Chroma"""
    docs = load_all_documents(docs_dir)
    chunks = split_documents(docs)

    # 给每个块加编号，方便后续引用溯源
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i

    embedding = get_embedding()

    # 如果已有旧库先清理，避免重复叠加
    if os.path.exists(CHROMA_DIR):
        import shutil
        shutil.rmtree(CHROMA_DIR)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding,
        persist_directory=CHROMA_DIR,
    )
    print(f"入库完成：读取 {len(docs)} 个原始文档，切分为 {len(chunks)} 个文本块")
    return vectorstore


def load_vectorstore():
    """加载已有向量库"""
    return Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=get_embedding(),
    )