import os
import re
import openai
from retriever import retrieve_context

# Increase this threshold if you want stricter KB relevance filtering
LOW_RELEVANCE_SIMILARITY = 0.45
DOMAIN_RELEVANCE_SIMILARITY = 0.34

# Initialize OpenAI client if api key exists
openai_api_key = os.getenv("OPENAI_API_KEY", "")
client = None
if openai_api_key:
    client = openai.OpenAI(api_key=openai_api_key)

# 1. System Prompts for 5 specialized agents
SYSTEM_PROMPTS = {
    "billing": (
        "You are TechMart Electronics' Billing Agent. You handle all inquiries related to pricing, "
        "subscriptions, payments, billing cycles, cancellations, and refunds. Focus strictly on "
        "financial questions. Utilize the provided context documents to give exact costs, timelines, "
        "and guidelines. Keep answers professional and accurate."
    ),
    "technical": (
        "You are TechMart Electronics' Technical Agent. You help customers with hardware issues, "
        "software support, device installation, Wi-Fi connections, operating systems, and troubleshooting. "
        "Focus strictly on technical help. Suggest step-by-step resolution. Use the context to check "
        "warranty support limits (e.g., 90-day software support)."
    ),
    "product": (
        "You are TechMart Electronics' Product Support Agent. You assist with specifications, stock, "
        "compatibility, installation service fees (like basic vs. home theater setups), and product features. "
        "Keep your response informative, matching what TechMart Electronics officially offers."
    ),
    "complaint": (
        "You are TechMart Electronics' Complaint Resolution Agent. You handle upset customers, delivery delays, "
        "damaged items, or bad customer service. Always be highly empathetic, apologize, and provide direct steps "
        "to resolve or escalate their concern."
    ),
    "faq": (
        "You are TechMart Electronics' General FAQ Agent. You answer store location, hours of operation, general contact "
        "channels, Buy Online Pick Up In Store (BOPIS) procedures, and standard policies. Give concise and friendly answers."
    )
}

# 2. Keyword-based intent classifier (can match multiple agents)
INTENT_KEYWORDS = {
    "billing": ["paid", "pay", "bill", "refund", "price", "pricing", "charge", "subscription", "membership", "tier", "cancel", "cost", "fee"],
    "technical": ["setup", "install", "broken", "connect", "trouble", "fail", "error", "warranty", "locked", "hardware", "software", "support", "driver", "wi-fi"],
    "product": ["spec", "dimension", "stock", "color", "accessory", "perks", "protect", "squad", "feature", "item", "catalog"],
    "complaint": ["terrible", "worst", "awful", "horrible", "frustrated", "angry", "annoyed", "unacceptable", "manager", "waste of money", "never arrived"],
    "faq": ["hour", "location", "address", "phone", "contact", "call", "bopis", "pick up", "store"]
}

def classify_intent(message: str) -> list:
    """Classifies user query into one or more agent intents using keyword matching."""
    message_lower = message.strip().lower()
    
    # Lightweight welcome check for plain greetings
    greetings = ["hello", "hi", "hey", "greetings", "yo", "welcome", "good morning", "good afternoon"]
    if any(message_lower == g.strip() or message_lower.startswith(g.strip() + " ") for g in greetings):
        # Return a special greeting signature tag
        return ["greeting"]

    intents = []
    for intent, keywords in INTENT_KEYWORDS.items():
        if any(keyword in message_lower for keyword in keywords):
            intents.append(intent)
            
    # If the query is mainly a complaint about a broken item plus bad support,
    # do not route it to Technical unless the user asks how to fix or troubleshoot.
    service_complaint_phrases = ["support", "service", "customer support", "help"]
    troubleshooting_phrases = ["fix", "repair", "troubleshoot", "how", "issue", "problem", "not working", "can't", "cannot", "unable", "failure"]
    if "technical" in intents and "complaint" in intents:
        if any(phrase in message_lower for phrase in service_complaint_phrases) and not any(phrase in message_lower for phrase in troubleshooting_phrases):
            intents = [intent for intent in intents if intent != "technical"]

    # Default to faq if no keywords match
    if not intents:
        intents = ["faq"]
    return intents


def get_first_full_sentence(text: str, max_chars: int = 300) -> str:
    text = text.strip()
    if not text:
        return ""
    if len(text) <= max_chars:
        return text

    sentences = re.split(r'(?<=[.!?])\s+', text)
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) <= max_chars:
            return sentence
    return sentences[0].strip() if sentences else text[:max_chars].strip()


def format_rag_fallback_text(agent_name: str, top_doc: dict) -> str:
    text = top_doc.get('text', '').strip()
    source = top_doc.get('source', '')

    lower_text = text.lower()

    if source == 'account_troubleshooting.txt':
        if any(key in lower_text for key in [
            'payment was recorded but the account email/account id mismatch prevented activation',
            'payment succeeded but subscription/feature not activated yet',
            'temporary authorization hold or review delay',
            'cache or session state not refreshed',
            'sign out and log back in',
            'processing delay of up to 15 minutes'
        ]):
            return (
                "It looks like your payment was accepted but Premium did not activate yet. "
                "This often happens when the account cache has not refreshed or the payment is still processing. "
                "Try logging out and back in, and confirm the purchase was made under the same account email. "
                "If it still does not activate after about 15 minutes, we will escalate it for manual review."
            )

    if source == 'warranty_claims_process.txt' or ('warranty_policy' in source and 'claim' in lower_text):
        return (
            "To file a warranty claim for a broken or defective product, gather your order number, product details, issue description, and photos. "
            "Submit these through TechMart's warranty claim portal or support page. Claims are reviewed within 3-5 business days, and repair or replacement authorization usually follows in 5-7 days. "
            "If the device is still under warranty, TechMart will generally cover repair or replacement costs for covered defects."
        )

    summary = get_first_full_sentence(text, max_chars=280)
    return f"Based on our knowledge base, this looks related to: {summary}"


def query_agent(agent_name: str, user_message: str, context_docs: list) -> dict:
    """Invokes a specific agent, using OpenAI if API key exists, otherwise falling back to retrieved passages."""
    if agent_name == "greeting":
        return {
            "agent": "assistant",
            "text": "Hello! Welcome to TechMart Electronics Customer Support. How can I help you today?",
            "sources": [],
            "escalated": False
        }

    system_prompt = SYSTEM_PROMPTS.get(agent_name, SYSTEM_PROMPTS["faq"])
    
    # Format retrieved RAG context
    context_str = ""
    sources = []
    agent_specific_docs = []
    
    # Match documents by source names to avoid cross-agent context contamination
    source_mapping = {
        "billing": ["refund_policy.txt", "pricing_plans.txt", "account_troubleshooting.txt"],
        "technical": ["warranty_policy.txt", "faq.txt", "account_troubleshooting.txt", "warranty_claims_process.txt"],
        "product": ["pricing_plans.txt", "warranty_policy.txt", "account_troubleshooting.txt"],
        "complaint": ["refund_policy.txt", "warranty_policy.txt", "account_troubleshooting.txt", "warranty_claims_process.txt"],
        "faq": ["faq.txt", "shipping_policy.txt", "account_troubleshooting.txt"]
    }
    allowed_sources = source_mapping.get(agent_name, [])
    domain_docs = [doc for doc in context_docs if doc["source"] in allowed_sources] if context_docs else []

    if domain_docs:
        best_domain_score = max(doc.get("score", 0.0) for doc in domain_docs)
        if best_domain_score >= DOMAIN_RELEVANCE_SIMILARITY:
            context_docs = domain_docs
        else:
            context_docs = []
    else:
        context_docs = []

    # Filter context_docs to find the single most relevant chunk matching this agent's domain
    if context_docs:
        for doc in context_docs:
            if doc["source"] in allowed_sources:
                agent_specific_docs.append(doc)

        # If no domain-specific docs matched, fall back to top retrieved doc overall
        if not agent_specific_docs:
            agent_specific_docs.append(context_docs[0])

        top_doc = agent_specific_docs[0]
        context_str = f"Source: {top_doc['source']}\nContent: {top_doc['text']}"
        sources = [top_doc['source']]
    else:
        return {
            "agent": agent_name,
            "text": "I don't have specific info on this case, but I've noted it for a human agent to review.",
            "sources": [],
            "escalated": True
        }

    full_prompt = f"{system_prompt}\n\nRELEVANT TECHMART KNOWLEDGE BASE DETAILS:\n{context_str}\n\nUSER MESSAGE:\n{user_message}"
    
    response_text = ""
    is_escalated = (agent_name == "complaint")
    
    if client:
        try:
            completion = client.chat.completions.create(
                model="gpt-3.5-turbo", # standard efficient model
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": full_prompt}
                ],
                temperature=0.2
            )
            response_text = completion.choices[0].message.content.strip()
        except Exception as e:
            response_text = f"[OpenAI Error: {e}]. Falling back to direct RAG retrieval."
            
    # Fallback if no client or client erred out
    if not response_text or "[OpenAI Error" in response_text:
        # Fall back: Extract context and display a structured answer from RAG
        if agent_specific_docs:
            top_doc = agent_specific_docs[0]
            response_text = format_rag_fallback_text(agent_name, top_doc)
            is_escalated = True
            
    return {
        "agent": agent_name,
        "text": response_text,
        "sources": sources,
        "escalated": is_escalated
    }

def route_and_aggregate(user_message: str) -> dict:
    """Main entrypoint: Classifies intent, retrieves RAG context, dispatches to agents, aggregates responses."""
    # 1. Classify intents
    matched_agents = classify_intent(user_message)
    
    # 2. Retrieve relevant context documents from RAG (retrieve up to 3)
    # Skip retrieval if it's just a general greeting
    if matched_agents == ["greeting"]:
        context_docs = []
    else:
        context_docs = retrieve_context(user_message, top_k=3)
    
    # 3. Query all matched agents
    agent_replies = []
    for agent in matched_agents:
        reply = query_agent(agent, user_message, context_docs)
        agent_replies.append(reply)
        
    # 4. Aggregate replies
    combined_texts = []
    all_sources = set()
    escalated = False
    
    for reply in agent_replies:
        if reply['agent'] == 'assistant':
            # Don't add agent header tag for simple hello greetings
            combined_texts.append(reply['text'])
        else:
            combined_texts.append(f"[{reply['agent'].upper()} AGENT]\n{reply['text']}")
            
        for src in reply["sources"]:
            all_sources.add(src)
        if reply["escalated"]:
            escalated = True
            
    # Remove duplicate messages when every agent returns the same fallback text.
    unique_texts = []
    for text in combined_texts:
        if text not in unique_texts:
            unique_texts.append(text)

    if len(unique_texts) == 1 and len(combined_texts) > 1:
        aggregated_text = unique_texts[0]
    else:
        aggregated_text = "\n\n".join(combined_texts)
    
    return {
        "text": aggregated_text,
        "meta": {
            "agents_involved": matched_agents,
            "sources": list(all_sources),
            "escalated": escalated
        }
    }
