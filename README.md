# Multi-Document Conversational RAG Chatbot

A powerful conversational chatbot that uses Retrieval-Augmented Generation (RAG) to answer questions about multiple PDF documents. Built with Streamlit, LangChain, and powered by the Groq API and OpenAI embeddings.

## Features

- 📄 **Multi-Document Support**: Upload and process multiple PDF files simultaneously
- 💬 **Conversational Interface**: Maintain context across multiple turns with chat history
- 🔍 **Intelligent Retrieval**: Uses vector embeddings to find relevant document sections
- 🚀 **Fast Processing**: Powered by Groq's high-speed LLM inference
- 🧠 **Advanced Embeddings**: Utilizes OpenAI's text-embedding-3-large model
- 💾 **Session Management**: Persistent session management for multiple conversations

## Prerequisites

- Python 3.8 or higher
- Groq API Key ([Get one here](https://groq.com))
- OpenAI API Key ([Get one here](https://platform.openai.com))

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd RAG_Chatbot
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Create a `.env` file with your API keys:
```env
OPENAI_API_KEY=your_openai_api_key_here
GROQ_API_KEY=your_groq_api_key_here
```

## Usage

1. Start the Streamlit application:
```bash
streamlit run rag.py
```

2. Open your browser and navigate to `http://localhost:8501`

3. Enter your Groq API key when prompted

4. Upload one or more PDF files

5. Start asking questions about the content of your documents

## Architecture

- **Document Loading**: PyPDF loader processes uploaded PDF files
- **Text Splitting**: RecursiveCharacterTextSplitter segments documents for better retrieval
- **Vector Store**: Chroma or FAISS stores document embeddings
- **Retrieval**: LangChain's retrieval chains handle context-aware document retrieval
- **LLM**: Groq's Llama 3.3 70B model generates responses
- **Chat Memory**: Maintains conversation history within sessions

## Dependencies

See `requirements.txt` for complete list of dependencies:
- `streamlit` - Web UI framework
- `langchain` - LLM orchestration framework
- `langchain-groq` - Groq integration
- `langchain-openai` - OpenAI embeddings
- `chromadb` - Vector database
- `faiss-cpu` - Vector search library
- `pypdf` - PDF processing
- And more...

## Configuration

### LLM Model
The default model is `llama-3.3-70b-versatile` from Groq. You can modify this in `rag.py`.

### Embeddings
The default embeddings model is `text-embedding-3-large` from OpenAI. You can change this in the embeddings configuration.

### Session Management
Session IDs allow you to maintain separate conversation histories. The default session ID is `"default_session"`.

## Troubleshooting

- **API Key Errors**: Ensure your API keys are correctly set in the `.env` file
- **PDF Processing Issues**: Verify your PDFs are readable and not corrupted
- **Memory Issues**: For large PDFs, consider processing them in batches
- **Slow Responses**: Check your internet connection and API rate limits

## Security

- Never commit `.env` files to version control
- Keep your API keys confidential
- Use environment variables for sensitive information

## License

This project is open source and available under the MIT License.

## Contributing

Contributions are welcome! Please feel free to submit a pull request.

## Support

For issues or questions, please open an issue on the repository.
