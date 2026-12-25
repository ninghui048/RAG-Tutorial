"""LangChain 测试：调用本地 kapri (llama.cpp) 的 embedding 服务。

服务启动方式（在项目根目录、已激活 .venv 的前提下）：
    kapri serve

服务兼容 OpenAI API，默认监听 http://127.0.0.1:11434/v1，
当前加载的模型为 qwen-qwen3-embedding-0.6b（中英双语表现较好）。
"""

import numpy as np
from langchain_openai import OpenAIEmbeddings

# 本地 kapri 服务（OpenAI 兼容接口，无需真实 API key）
embeddings = OpenAIEmbeddings(
    model="qwen-qwen3-embedding-0.6b",
    base_url="http://127.0.0.1:11434/v1",
    api_key="not-needed",
)


def cosine_similarity(vec1: list[float], vec2: list[float]) -> float:
    """计算两个向量的余弦相似度。"""
    a, b = np.array(vec1), np.array(vec2)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_single_embedding():
    """测试单条文本嵌入。"""
    vector = embeddings.embed_query("你好，世界")
    print(vector)
    print(len(vector))  # 输出前 5 个维度

def test_batch_embedding():
    """测试批量文本嵌入。"""
    texts = ["机器学习", "深度学习", "今天天气很好"]
    vectors = embeddings.embed_documents(texts)
    print(f"[批量嵌入] 共 {len(vectors)} 条, 每条维度: {len(vectors[0])}")


def test_similarity_search():
    """测试语义相似度检索（中英文混合）。"""
    docs = [
        "Python 是一种编程语言",
        "Machine learning enables AI applications",
        "深度学习使用神经网络",
        "Cats are popular pets",
    ]
    query = "人工智能和机器学习"

    doc_vectors = embeddings.embed_documents(docs)
    query_vector = embeddings.embed_query(query)

    ranked = sorted(
        ((cosine_similarity(query_vector, dv), doc) for doc, dv in zip(docs, doc_vectors)),
        key=lambda x: x[0],
        reverse=True,
    )
    print(f"\n[相似度检索] 查询: {query}")
    for score, doc in ranked:
        print(f"  {score:.4f}  {doc}")


if __name__ == "__main__":
    test_single_embedding()
    # test_batch_embedding()
    # test_similarity_search()
