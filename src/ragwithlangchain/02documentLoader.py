import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)


import os
import tempfile
from pathlib import Path
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    TextLoader,
    WebBaseLoader,
    DirectoryLoader,
    PyPDFLoader,
)
from bs4 import BeautifulSoup
from dotenv import load_dotenv
load_dotenv()



def load_text_file(file_path: str = None) -> str:
    """
    Load the content of a text file.

    Args:
        file_path (str): The path to the text file.

    Returns:
        str: The content of the text file.
    """
    with tempfile.NamedTemporaryFile(delete=False,suffix=".txt") as temp_file:
        temp_file.write(b"Hello, this is a sample text file.\n")
        temp_file_path = temp_file.name

    try:
        # load the text file using TextLoader
        loader = TextLoader(temp_file_path)
        documents = loader.load()

        print(f"Loaded {len(documents)} document(s) from {temp_file_path}")
        # Print the first 100 characters of the content
        print(f"Content preview: {documents[0].page_content[:100]}")  
        # Print the metadata of the first document
        print(f"Metadata: {documents[0].metadata}")  
        # print the content of the loaded documents
        # for doc in documents:
        #     print("Loaded document content:")
        #     print(doc)
        #     print(doc.page_content)

    finally:
        # Clean up the temporary file
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
    pass

def load_pdf_file(pdf_path: str)->None:

    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    print(f"Loaded {len(documents)} document(s) from {pdf_path}")

    for i ,doc in enumerate(documents):
        print(f"Document {i+1} content:")
        print(doc.page_content)
        print(f"Metadata: {doc.metadata}")
    
    pass



def load_web_page(url: str)->None:

    loader = WebBaseLoader(url)
    documents = loader.load()

    print(f"Loaded {len(documents)} document(s) from {url}")
    print(f"Source: {documents[0].metadata.get('source', 'N/A')}")
    print(f"Content length: {len(documents[0].page_content)} characters")
    print(f"Content preview: {documents[0].page_content[:200]}")  



def lazy_loader():
    '''
        演示 LangChain DirectoryLoader 懒加载（lazy loading）机制的示例函数。
        它的作用是：不一次性把所有文档读入内存，而是逐个按需加载临时目录中的文本文件。
    '''

    # create a temporary directory to store the downloaded web page
    with tempfile.TemporaryDirectory() as tmpdir:
        # create sample files
        for i in range(5):
            path = Path(tmpdir) / f"doc_{i}.txt"
            path.write_text(f"This is the content of document {i}. It contains some sample text for testing purposes.")

        loader = DirectoryLoader(tmpdir, glob="*.txt",loader_cls=TextLoader)


        print(f"Initializing lazy loading for documents in {tmpdir}")
        for doc in loader.lazy_load():
            print(f"Loaded document content: {doc.page_content[:100]}")
            print(f"Metadata: {doc.metadata['source']}")
    
    pass
def doc_structure():
    '''
    Demonstrates the structure of a Document object in LangChain.
    It creates a sample Document with page content and metadata, and prints its structure.
    
    '''

    doc = Document(
        page_content="This is a sample document.",
        metadata={
            "source": "manual_creation.txt",
            "author": "Paulo",
            "length": 30,
            "tags": ["sample", "test"],
            "created_at": "2024-06-01",
        },
    )

    print("Document Structure:")
    print(f"  page_content (type): {type(doc.page_content)}")
    print(f"  page_content: {doc.page_content}")
    print(f"  metadata: {doc.metadata}")



if __name__ == "__main__":
    # Example usage
    # load_text_file()

    # load_pdf_file("../docs/langchain_demo.pdf")

    # load_web_page("https://www.baidu.com")

    # lazy_loader()

    doc_structure()