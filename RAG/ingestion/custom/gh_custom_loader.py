import requests
import anthropic
import base64
import httpx
import os
import json
from typing import List, Optional
from openai import OpenAI
from llama_index.readers.web import MainContentExtractorReader
from langchain.schema import Document 
from llmsherpa.readers import LayoutPDFReader
from llmsherpa.readers import Document as LSDocument
from main_content_extractor import MainContentExtractor


class CustomMainContentExtractorReader(MainContentExtractorReader):
    def __init__(self, text_format: str = "markdown") -> None:
        super().__init__(text_format=text_format)

    def load_data_default(self, urls: List[str]) -> List[Document]:
        """Load data from the input directory.

        Args:
            urls (List[str]): List of URLs to scrape.

        Returns:
            List[Document]: List of documents.

        """
        if not isinstance(urls, list):
            raise ValueError("urls must be a list of strings.")

        documents = []
        for url in urls:
            response = requests.get(url).text
            response = MainContentExtractor.extract(
                response, output_format=self.text_format, include_links=True
            )

            documents.append(Document(page_content=response))

        return documents

    def load_data(self, urls: List[str]) -> List[Document]:
        if not isinstance(urls, list):
            raise ValueError("urls must be a list of strings.")

        documents = []
        for url in urls:
            response = requests.get(url).text
            text_content = MainContentExtractor.extract(
                response, output_format=self.text_format, include_links=True
            )

            # Extract images and obtain their descriptions
            images_info = MainContentExtractor.extract_images(response)
            image_descriptions = {img['url']: self.get_image_description(img['url'], "anthropic") for img in images_info.values()}

            # Replace image URLs in the text content with their descriptions
            for image_url, description in image_descriptions.items():
                image_tag = f"![{images_info[image_url]['alt']}]({image_url})"
                formatted_description = f"[FIGURE: {description}](LINK:{image_url})\n\n"
                text_content = text_content.replace(image_tag, formatted_description)

            #POSSIBLY REPLACE AT A LEVEL LOWER for images description

            # Append the modified text content as a single Document object
            #metadata = {"source": url}
            documents.append(Document(page_content=text_content))

        return documents

    def get_image_description(self, image_url: str, client_type: str = "openai") -> str:
        """
        Makes an API call to OpenAI's GPT-4 Turbo with Vision to get a description of an image.
        """
        try:
            if client_type == "openai":
                client = OpenAI()
                response = client.chat.completions.create(
                    model="gpt-4-turbo",
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "You are an expert in Retrieval Augemented Generation (RAG) framework. Describe this image in details and its components."},
                                {"type": "image_url", "image_url": {"url": image_url}},
                            ],
                        }
                    ],
                    max_tokens=600
                )
                llm_response = response.choices[0].message.content

            elif client_type == "anthropic":
                client = anthropic.Anthropic()
                image_media_type = self.get_image_media_type(image_url)
                image_data = base64.b64encode(httpx.get(image_url).content).decode("utf-8")
                response = client.messages.create(
                    model="claude-3-opus-20240229", #claude-3-sonnet-20240229
                    max_tokens=600,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": image_media_type,
                                        "data": image_data,
                                    },
                                },
                                {
                                    "type": "text",
                                    "text": "You are an expert in Retrieval Augemented Generation (RAG) framework. Describe this image in details and its components."
                                }
                            ],
                        }
                    ],
                )
                llm_response = response.content[0].text
            else:
                raise ValueError(f"Invalid client type: {client_type}. Supported types are 'openai' and 'anthropic'.")
            
            print(llm_response)
            return llm_response
            
        except Exception as e:
            print(f"Failed to retrieve image description due to: {e}")
            return "Description unavailable"
        
    def get_image_media_type(self, image_url: str) -> str:
        """
        Determines the media type of the image based on the URL extension.
        """
        extension = image_url.split(".")[-1].lower()
        if extension in ["jpg", "jpeg"]:
            return "image/jpeg"
        elif extension == "png":
            return "image/png"
        elif extension == "gif":
            return "image/gif"
        elif extension == "webp":
            return "image/webp"
        else:
            raise ValueError(f"Unsupported image format: {extension}")

class CustomLayoutPDFReader(LayoutPDFReader):
    def read_pdf(self, path_or_url, contents=None):
        """
        Enhanced read_pdf to ensure compatibility with both absolute and relative file paths.
        """
        if contents is not None:
            pdf_file = (os.path.basename(path_or_url), contents, 'application/pdf')
        else:
            if os.path.isfile(path_or_url):
                # It's a valid file path, handle it directly
                file_name = os.path.basename(path_or_url)
                with open(path_or_url, "rb") as f:
                    file_data = f.read()
                    pdf_file = (file_name, file_data, 'application/pdf')
            else:
                # Assume it's a URL and try to download the PDF
                pdf_file = self._download_pdf(path_or_url)
        
        # This part remains unchanged, as it handles the PDF parsing
        parser_response = self._parse_pdf(pdf_file)
        response_json = json.loads(parser_response.data.decode("utf-8"))
        blocks = response_json['return_dict']['result']['blocks']
        # Assuming Document is a class from llmsherpa or defined elsewhere in your code
        return LSDocument(blocks)