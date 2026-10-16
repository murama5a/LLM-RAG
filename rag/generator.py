from config.settings import settings

def generate_answer(llm, query, docs):
    context = "\n---\n".join(doc.page_content for doc in docs)
    messages = settings.get_active_prompt().format_messages(context=context, question=query)
    
    for chunk in llm.stream(messages):
        if chunk.content:
            yield chunk.content