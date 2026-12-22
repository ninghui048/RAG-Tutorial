import os
import tempfile
from pathlib import Path
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
from langchain_community.document_loaders import (
    TextLoader,
)
from dotenv import load_dotenv
load_dotenv()



def load_text_file(file_path: str) -> str:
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

        # print the content of the loaded documents
        for doc in documents:
            print("Loaded document content:")
            print(doc)
            print(doc.page_content)

    finally:
        # Clean up the temporary file
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
    pass
if __name__ == "__main__":
    # Example usage
    sample_file_path = "sample.txt"
    load_text_file(sample_file_path)