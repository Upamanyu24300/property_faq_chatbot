def query_chatbot(question, n_results=3):
    """
    Query the chatbot with a question and get an answer using RAG
    """
    # Create embedding for the question
    question_embedding = model.encode([question])
    
    # Search for relevant documents
    results = collection.query(
        query_embeddings=question_embedding.tolist(),
        n_results=n_results
    )
    
    # Extract relevant context
    context = "\n\n".join(results['documents'][0])
    
    # Create prompt for OpenAI
    prompt = f"""
You are a helpful assistant for Buteak Suites hotel. Answer the user's question based on the provided context.
If the information is not available in the context, say so politely.

Context:
{context}

Question: {question}

Answer:
"""
    
    # Get response from OpenAI (updated for v1.0+)
    try:
        from openai import OpenAI
        client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a helpful hotel assistant."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=300,
            temperature=0.7
        )
        answer = response.choices[0].message.content.strip()
    except Exception as e:
        answer = f"Sorry, I encountered an error: {str(e)}"
    
    return {
        'question': question,
        'answer': answer,
        'relevant_docs': results['documents'][0],
        'distances': results['distances'][0]
    }

print("RAG query function created successfully!")