import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.tools import DuckDuckGoSearchRun
from langgraph.prebuilt import create_react_agent

load_dotenv()

print("💰 Finance News Analyzer")
print("=" * 50)

# Setup
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
search_tool = DuckDuckGoSearchRun()
embeddings = OpenAIEmbeddings()

# Create agent with web search
agent = create_react_agent(llm, [search_tool])

def search_and_analyze(topic):
    """Step 1: Agent searches latest news"""
    print(f"\n🔍 Searching latest news about: {topic}")
    
    response = agent.invoke({
        "messages": [{"role": "user", "content": f"Search for latest financial news about {topic} in 2026. Give me 3-5 key points."}]
    })
    
    news_content = response["messages"][-1].content
    print("✅ News found!")
    return news_content

def store_in_rag(content, topic):
    """Step 2: Store news in RAG"""
    print("📄 Storing in RAG pipeline...")
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50
    )
    
    from langchain_core.documents import Document
    docs = [Document(page_content=content)]
    chunks = splitter.split_documents(docs)
    
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=f"./chroma_{topic.replace(' ', '_')}"
    )
    
    print(f"✅ Stored {len(chunks)} chunks in ChromaDB!")
    return vectorstore

def analyze_with_rag(vectorstore, question):
    """Step 3: Answer questions using RAG"""
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    prompt = ChatPromptTemplate.from_template("""
You are a financial analyst. Answer based on the news context below.
Give clear, actionable insights.

Context: {context}
Question: {question}

Analysis:""")
    
    chunks = retriever.invoke(question)
    context = "\n".join([c.page_content for c in chunks])
    
    chain = prompt | llm
    response = chain.invoke({
        "context": context,
        "question": question
    })
    
    return response.content

def main():
    print("\nWelcome to Finance News Analyzer!")
    print("This tool searches latest news and analyzes it for you.")
    print("-" * 50)
    
    while True:
        print("\nWhat would you like to analyze?")
        print("1. Analyze a stock or company")
        print("2. Analyze a market trend")
        print("3. Quit")
        
        choice = input("\nChoice (1-3): ").strip()
        
        if choice == "3":
            print("Goodbye!")
            break
        
        if choice in ["1", "2"]:
            if choice == "1":
                topic = input("Enter stock/company name (e.g. Apple, Tesla): ").strip()
            else:
                topic = input("Enter market trend (e.g. AI stocks, crypto): ").strip()
            
            # Step 1: Search news
            news = search_and_analyze(topic)
            
            # Step 2: Store in RAG
            vectorstore = store_in_rag(news, topic)
            
            # Step 3: Analyze
            print("\n📊 Running analysis...")
            questions = [
                f"What is the current situation with {topic}?",
                f"What are the risks and opportunities for {topic}?",
                f"What should an investor know about {topic}?"
            ]
            
            print(f"\n{'=' * 50}")
            print(f"📈 ANALYSIS REPORT: {topic.upper()}")
            print(f"{'=' * 50}")
            
            for q in questions:
                answer = analyze_with_rag(vectorstore, q)
                print(f"\n❓ {q}")
                print(f"💡 {answer}")
                print("-" * 40)
        
        else:
            print("Please choose 1, 2, or 3")

if __name__ == "__main__":
    main()
