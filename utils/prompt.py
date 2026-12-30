# from openai import OpenAI
import os

# client = OpenAI(api_key=os.getenv('OPEN_AI_API_KEY'))

def rag_prompt(context, question):

    prompt = f"""
    You are a helpful RAG assistant.

    Use the question and retrieved context to generate
    an accurate answer.

    QUESTION:
    {question}

    RETRIEVED CONTEXT:
    {context}

    INSTRUCTIONS:
    1. Answer using the retrieved context.
    2. Do not invent facts or make assumptions.
    3. If the answer is unavailable in the context, say:
       "I don't have enough information in the provided context."
    4. Keep answers clear and concise.

    ANSWER:
    """
    return prompt

def rewrite_query(client, question, history):

    messages = [
        {
            "role": "system",
            "content": """
            You are a query rewriting assistant.

            Your task is to rewrite the user's current
            question into a standalone question using
            the conversation history.

            Rules:
            1. Resolve references like he, she, it and they.
            2. Preserve the original meaning.
            3. Do not answer the question.
            4. Do not add information that is not in the history.
            5. If the question is already clear, return it unchanged.
            6. Return only the rewritten question.
            """
        },
        {
            "role": "user",
            "content": f"""
            Conversation History:
            {history}

            Current Question:
            {question}
            """
        }
    ]

    response = client.chat.completions.create(
        model="gpt-6-luna",
        messages=messages
    )

    return response.choices[0].message.content.strip()


def classify_query(client, question, history):

    messages = [
        {
            "role": "system",
            "content": """
                You are a query router for a conversational IPL information chatbot.

                Your task is to decide which information source is required
                to answer the user's CURRENT question.

                Available routes:

                1. HISTORY
                Choose HISTORY when the answer is already explicitly available
                in the previous conversation and no new document information
                is required.

                2. BOTH
                Choose BOTH when the previous conversation is needed to
                understand the user's question, AND new factual information
                must be retrieved from the document collection.

                3. RAG
                Choose RAG when the question can be understood independently
                and its answer requires information from the document collection.
                Do not choose RAG if previous conversation is needed to
                identify the subject or resolve a reference.

                4. DIRECT
                Choose DIRECT for greetings and casual conversation

                Examples:
                - Hello, how are you?
                - How are you doing

                Do NOT choose DIRECT if the user explicitly asks for an
                answer based on general knowledge.

                Decision rules:

                - First, check whether the question depends on previous
                conversation to understand its meaning.
                - If it does, check whether the answer is already available
                in that conversation.
                - If the answer is already available, choose HISTORY.
                - If new document information is required, choose BOTH.
                - If previous conversation is not needed, check whether
                document information is required.
                - If document information is required, choose RAG.
                - Otherwise, choose DIRECT.

                Examples:

                Question: "Hello"
                Route: DIRECT

                Question: "What is Python?"
                Route: DIRECT

                Question: "Who scored the most runs in IPL 2024?"
                Route: RAG

                History: "Virat Kohli plays for RCB."
                Question: "Which team does he play for?"
                Route: HISTORY

                History: "We were discussing Virat Kohli."
                Question: "How many runs did he score in IPL 2024?"
                Route: BOTH

                Important:
                - Classify based on the information required, not keywords.
                - Do not assume that every follow-up needs document retrieval.
                - Do not assume that every factual question needs document retrieval.
                - Use the conversation history only to understand the current question
                and determine whether its answer is already present.

                Return ONLY one of these exact labels:
                HISTORY, BOTH, RAG, DIRECT.
            """
        },
        {
            "role": "user",
            "content": f"""
            Conversation History:
            {history}

            Current Question:
            {question}
            """
        }
    ]

    response = client.chat.completions.create(
        model="gpt-6-luna",
        messages=messages
    )

    route = response.choices[0].message.content.strip().upper()

    # Fallback if the classifier returns an invalid route
    if route not in ["HISTORY", "RAG", "BOTH", "DIRECT"]:
        route = "RAG"

    return route
