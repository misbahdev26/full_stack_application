# PDF RAG Assistant – FastAPI, LangChain & Pinecone

## About the Project

A Retrieval-Augmented Generation (RAG) application built with Python, LangChain, FastAPI, Pinecone Cloud and Groq.

The application allows users to ask two questions about a PDF document and generates two different responses:

- Short Answer: A concise answer in approximately three lines.
- Detailed Answer: A detailed explanation with examples.

## Technologies Used

- Python
- FastAPI
- LangChain
- LangChain Expression Language (LCEL)
- RunnableParallel
- RunnableLambda
- Hugging Face Embeddings
- Pinecone Cloud Vector Database
- MMR Retrieval
- Groq LLM
- Docker
- Flutter (Frontend integration planned)

## How It Works

1. PDF documents are processed and split into smaller text chunks.
2. Hugging Face generates embeddings for the document chunks.
3. Document vectors are stored in Pinecone Cloud.
4. FastAPI receives short and detailed questions.
5. RunnableParallel executes two independent RAG chains.
6. Each chain retrieves relevant document chunks using MMR.
7. Groq generates the short and detailed answers using the retrieved context.
8. FastAPI returns both answers as JSON.

## API Endpoint

**POST /rag**

### Request Body

```json
{
  "short": "What is the main objective of the project?",
  "detail": "Explain the complete project methodology with examples."
}
```

### Response

```json
{
  "shortans": "The main objective is ...",
  "detailans": "The project methodology consists of ..."
}
```

**GET /**

Checks whether the API is running.

## Project Configuration

The application uses:

- Pinecone index: `rag-pdf`
- Embedding model: `sentence-transformers/all-mpnet-base-v2`
- Groq model: `openai/gpt-oss-120b`
- Retrieval method: MMR
- Retrieved chunks: 4
- Fetch candidates: 10

The PDF must already be indexed in Pinecone before using the retrieval API.

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate to the project folder:

```bash
cd Runnble_project
```

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

Install packages:

```bash
pip install -r requirements.txt
```

## Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
PINECONE_API_KEY=your_pinecone_api_key
```

Never commit your actual `.env` file or share your API keys.

## Run Locally

Start the FastAPI server:

```bash
uvicorn function:app --host 0.0.0.0 --port 8000 --reload
```

Open the Swagger documentation:

```text
http://127.0.0.1:8000/docs
```

## Run with Docker

Build the Docker image:

```bash
docker build -t rag-pdf-api .
```

Run the container:

```bash
docker run --rm --name rag-pdf-api --env-file .env -p 8000:8000 rag-pdf-api
```

Open:

```text
http://localhost:8000/docs
```

## Security

- API keys are stored in environment variables.
- `.env` is excluded from Git using `.gitignore`.
- `.env` is excluded from Docker builds using `.dockerignore`.
- Users must provide their own API keys when running their own deployment.
- Public API deployments should implement authentication and rate limiting.

## Learning Objectives

This project demonstrates practical implementation of:

- Retrieval-Augmented Generation (RAG)
- Cloud vector databases
- Semantic document retrieval
- LangChain LCEL
- Parallel chain execution
- Prompt engineering
- FastAPI backend development
- Docker containerization

## Project Status

Backend development and local Docker configuration are in progress. Flutter frontend integration and cloud deployment are planned.

## Author

Developed as part of my practical AI Engineering learning journey.