from openai import AzureOpenAI
import ssl
import httpx
from config import settings


class AIClient:
    def __init__(self):
        # Create SSL context if CA bundle is provided
        """
        self.http_client = None
        if settings.CA_BUNDLE_PATH:
            context = ssl.create_default_context()
            context.load_verify_locations(settings.CA_BUNDLE_PATH)
            
            # Set up headers for Service Registry if API key is provided
            headers = {"Content-Type": "application/json"}
            if settings.SERVICE_REGISTRY_API_KEY:
                headers["X-Api-Key"] = settings.SERVICE_REGISTRY_API_KEY
            
            self.http_client = httpx.Client(verify=context, headers=headers)
        
            """

        # If you are using ServiceRegistry - adjust the headers accordingly
        headers = {
            "X-Api-Key": settings.AZURE_OPENAI_API_KEY,
            "Content-Type": "application/json"
        }

        # Create an SSL context using the provided CA bundle
        # Build a custom client with Walmart CAs and Headers built into it
        context = ssl.create_default_context()
        context.load_verify_locations(settings.CA_BUNDLE_PATH)
        client = httpx.Client(verify=context, headers=headers)


        # Initialize the Embedding client
        self.embedding_client = AzureOpenAI(
            api_key=settings.AZURE_OPENAI_API_KEY,
            http_client=client,
            azure_endpoint=settings.AZURE_OPENAI_ENDPOINT,
            azure_deployment=settings.AZURE_EMBEDDING_DEPLOYMENT,
            api_version=settings.AZURE_OPENAI_API_VERSION
        )
        
        # Initialize the Generation client
        self.generation_client = AzureOpenAI(
            api_key=settings.AZURE_OPENAI_API_KEY,
            http_client=client,
            azure_endpoint=settings.AZURE_OPENAI_ENDPOINT,
            azure_deployment=settings.AZURE_GENERATION_DEPLOYMENT,
            api_version=settings.AZURE_OPENAI_API_VERSION
        )

    def embed_text(self, text: str) -> list:
        """Generate embeddings using Azure OpenAI embedding client."""
        response = self.embedding_client.embeddings.create(
            input=text,
            model="text-embedding-3-small"
        )
        return response.data[0].embedding

    def chat_with_rag(self, context: str, question: str, history: list[str] = None):
        """Generate chat response using Azure OpenAI generation client."""
        if history is None:
            history = []
            
        SYSTEM_PROMPT = """
        Human: You are an AI assistant. You are able to find answers to the questions from the contextual passage snippets provided.
        """

        # Include history in the prompt if provided
        history_text = "\n".join(history) if history else ""
        
        USER_PROMPT = f"""
        Use the following pieces of information enclosed in <context> tags to provide an answer to the question enclosed in <question> tags.
        <history>
        {history_text}
        </history>
        <context>
        {context}
        </context>
        <question>
        {question}
        </question>

        Do not answer anything that is related to my competitors like Amazon and Target.

        """

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT}
        ]
        
        response = self.generation_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages
        )
        return response.choices[0].message.content


ai_client = AIClient()
