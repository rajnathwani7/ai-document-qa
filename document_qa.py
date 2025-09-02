"""
AI Document Q&A System
Author: Raj Nathani
GitHub: https://github.com/rajnathwani7
"""

import os
from dotenv import load_dotenv
from openai import OpenAI
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# Load environment variables
load_dotenv()

class DocumentQA:
    def __init__(self):
        api_key = os.getenv('OPENAI_API_KEY')
        if not api_key:
            raise ValueError("Please set OPENAI_API_KEY in .env file")
        self.client = OpenAI(api_key=api_key)
        self.chunks = []
        self.embeddings = []
    
    def load_document(self, file_path):
        """Load and chunk a text document"""
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        # Simple chunking by sentences
        sentences = text.split('.')
        self.chunks = [s.strip() for s in sentences if len(s.strip()) > 20]
        print(f"📄 Loaded document with {len(self.chunks)} chunks")
        
        # Generate embeddings for each chunk
        print("🔄 Generating embeddings...")
        self.embeddings = []
        for chunk in self.chunks:
            response = self.client.embeddings.create(
                model="text-embedding-3-small",
                input=chunk
            )
            self.embeddings.append(response.data[0].embedding)
        print("✅ Embeddings generated!")
    
    def find_relevant_context(self, question, top_k=3):
        """Find most relevant chunks for the question"""
        # Get embedding for question
        q_response = self.client.embeddings.create(
            model="text-embedding-3-small",
            input=question
        )
        q_embedding = q_response.data[0].embedding
        
        # Calculate similarities
        similarities = cosine_similarity([q_embedding], self.embeddings)[0]
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        relevant_chunks = [self.chunks[i] for i in top_indices]
        return relevant_chunks
    
    def answer_question(self, question):
        """Generate answer using RAG"""
        if not self.chunks:
            return "Please load a document first!"
        
        # Retrieve relevant context
        context_chunks = self.find_relevant_context(question)
        context = "\n".join(context_chunks)
        
        # Generate answer
        response = self.client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "Answer based on the provided context. If the answer isn't in the context, say so."},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
            ],
            temperature=0.7
        )
        
        return response.choices[0].message.content

def main():
    print("🤖 AI Document Q&A System")
    print("=" * 50)
    
    # Initialize system
    qa_system = DocumentQA()
    
    # Create a sample document for testing
    sample_text = """
    Artificial Intelligence is transforming the world. Machine learning models can now understand 
    and generate human language with remarkable accuracy. Large Language Models like GPT and Claude 
    are trained on vast amounts of text data. They use transformer architecture which was introduced 
    in 2017. The key innovation was the attention mechanism which allows models to process 
    sequences in parallel. RAG or Retrieval Augmented Generation combines search with generation 
    for more accurate and grounded responses. This technique is widely used in production systems 
    where accuracy and source attribution are important.
    """
    
    with open("sample_document.txt", "w") as f:
        f.write(sample_text)
    
    # Load document
    qa_system.load_document("sample_document.txt")
    
    # Interactive Q&A
    print("\n💬 Ask questions about the document (type 'quit' to exit)\n")
    
    while True:
        question = input("You: ")
        if question.lower() == 'quit':
            print("Goodbye! 👋")
            break
        
        answer = qa_system.answer_question(question)
        print(f"\n🤖 AI: {answer}\n")
        print("-" * 50)

if __name__ == "__main__":
    main()