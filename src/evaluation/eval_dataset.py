"""
Evaluation Dataset
===================
50 hand-crafted test queries with ground truth answers,
categorized by query type.

Distribution:
- 20 factoid  (specific facts/numbers)
- 15 analytical (explanatory/why questions)
- 10 comparative (comparing entities)
- 5  ambiguous  (vague queries needing clarification)

Each query includes:
- query: the question
- query_type: expected classification
- ground_truth: expected answer (for faithfulness/relevancy evaluation)
- expected_tickers: which companies should be in the retrieved chunks
- difficulty: easy/medium/hard
"""

EVAL_DATASET = [
    # ── FACTOID (20) ──
    {
        "query": "What was Apple's total net revenue in fiscal year 2023?",
        "query_type": "factoid",
        "ground_truth": "Apple's total net revenue in fiscal year 2023 was approximately $383.3 billion.",
        "expected_tickers": ["AAPL"],
        "difficulty": "easy",
    },
    {
        "query": "How much did Microsoft spend on research and development in 2023?",
        "query_type": "factoid",
        "ground_truth": "Microsoft's research and development expenses were approximately $27.2 billion in fiscal year 2023.",
        "expected_tickers": ["MSFT"],
        "difficulty": "easy",
    },
    {
        "query": "What was Tesla's total automotive revenue in 2023?",
        "query_type": "factoid",
        "ground_truth": "Tesla's total automotive revenue in 2023 was approximately $82.4 billion.",
        "expected_tickers": ["TSLA"],
        "difficulty": "easy",
    },
    {
        "query": "What is Alphabet's total number of employees?",
        "query_type": "factoid",
        "ground_truth": "Alphabet had approximately 182,000 full-time employees.",
        "expected_tickers": ["GOOGL"],
        "difficulty": "easy",
    },
    {
        "query": "What was Amazon's net income in fiscal year 2023?",
        "query_type": "factoid",
        "ground_truth": "Amazon's net income in fiscal year 2023 was approximately $30.4 billion.",
        "expected_tickers": ["AMZN"],
        "difficulty": "easy",
    },
    {
        "query": "What percentage of Apple's revenue comes from the iPhone?",
        "query_type": "factoid",
        "ground_truth": "iPhone revenue accounted for approximately 52% of Apple's total revenue.",
        "expected_tickers": ["AAPL"],
        "difficulty": "medium",
    },
    {
        "query": "What was Microsoft's operating income from the Intelligent Cloud segment?",
        "query_type": "factoid",
        "ground_truth": "Microsoft's Intelligent Cloud segment generated significant operating income, driven primarily by Azure growth.",
        "expected_tickers": ["MSFT"],
        "difficulty": "medium",
    },
    {
        "query": "How many vehicles did Tesla deliver in 2023?",
        "query_type": "factoid",
        "ground_truth": "Tesla delivered approximately 1.81 million vehicles in 2023.",
        "expected_tickers": ["TSLA"],
        "difficulty": "easy",
    },
    {
        "query": "What was Google Cloud's revenue in 2023?",
        "query_type": "factoid",
        "ground_truth": "Google Cloud revenue was approximately $33.1 billion in 2023.",
        "expected_tickers": ["GOOGL"],
        "difficulty": "medium",
    },
    {
        "query": "What is Amazon Web Services' operating margin?",
        "query_type": "factoid",
        "ground_truth": "AWS operating margin was approximately 24-30%.",
        "expected_tickers": ["AMZN"],
        "difficulty": "medium",
    },
    {
        "query": "What was Apple's gross margin in FY2023?",
        "query_type": "factoid",
        "ground_truth": "Apple's gross margin was approximately 44.1% in fiscal year 2023.",
        "expected_tickers": ["AAPL"],
        "difficulty": "medium",
    },
    {
        "query": "How much long-term debt does Microsoft have?",
        "query_type": "factoid",
        "ground_truth": "Microsoft had approximately $41.9 billion in long-term debt.",
        "expected_tickers": ["MSFT"],
        "difficulty": "medium",
    },
    {
        "query": "What was Tesla's free cash flow in 2023?",
        "query_type": "factoid",
        "ground_truth": "Tesla generated approximately $4.4 billion in free cash flow in 2023.",
        "expected_tickers": ["TSLA"],
        "difficulty": "hard",
    },
    {
        "query": "What is Alphabet's revenue from YouTube ads?",
        "query_type": "factoid",
        "ground_truth": "YouTube advertising revenue was approximately $31.5 billion in 2023.",
        "expected_tickers": ["GOOGL"],
        "difficulty": "medium",
    },
    {
        "query": "What was Amazon's total net sales in 2023?",
        "query_type": "factoid",
        "ground_truth": "Amazon's total net sales in 2023 were approximately $574.8 billion.",
        "expected_tickers": ["AMZN"],
        "difficulty": "easy",
    },
    {
        "query": "What is Apple's effective tax rate?",
        "query_type": "factoid",
        "ground_truth": "Apple's effective tax rate was approximately 14.7%.",
        "expected_tickers": ["AAPL"],
        "difficulty": "hard",
    },
    {
        "query": "How much did Microsoft pay in dividends in 2023?",
        "query_type": "factoid",
        "ground_truth": "Microsoft paid approximately $20.2 billion in dividends.",
        "expected_tickers": ["MSFT"],
        "difficulty": "hard",
    },
    {
        "query": "What was Tesla's energy generation and storage revenue?",
        "query_type": "factoid",
        "ground_truth": "Tesla's energy generation and storage segment revenue was approximately $6.0 billion.",
        "expected_tickers": ["TSLA"],
        "difficulty": "hard",
    },
    {
        "query": "How many active customers does Amazon Prime have?",
        "query_type": "factoid",
        "ground_truth": "Amazon has over 200 million Prime members globally.",
        "expected_tickers": ["AMZN"],
        "difficulty": "medium",
    },
    {
        "query": "What is Alphabet's capital expenditure?",
        "query_type": "factoid",
        "ground_truth": "Alphabet's capital expenditures were approximately $32.3 billion.",
        "expected_tickers": ["GOOGL"],
        "difficulty": "medium",
    },
    
    # ── ANALYTICAL (15) ──
    {
        "query": "What are the main risk factors facing Apple?",
        "query_type": "analytical",
        "ground_truth": "Apple's main risk factors include supply chain concentration, regulatory risks, competition, foreign exchange exposure, and dependence on key products like iPhone.",
        "expected_tickers": ["AAPL"],
        "difficulty": "easy",
    },
    {
        "query": "Explain Microsoft's cloud growth strategy.",
        "query_type": "analytical",
        "ground_truth": "Microsoft's cloud strategy centers on Azure, Microsoft 365, and Dynamics 365, focusing on hybrid cloud, AI integration, and enterprise digital transformation.",
        "expected_tickers": ["MSFT"],
        "difficulty": "medium",
    },
    {
        "query": "Why did Tesla's automotive margins decline?",
        "query_type": "analytical",
        "ground_truth": "Tesla's automotive margins declined due to price reductions to stimulate demand, increased raw material costs, and higher production costs from new factory ramp-ups.",
        "expected_tickers": ["TSLA"],
        "difficulty": "medium",
    },
    {
        "query": "What drives Alphabet's advertising revenue?",
        "query_type": "analytical",
        "ground_truth": "Alphabet's advertising revenue is driven by Google Search, YouTube, and Google Network, powered by user engagement, advertiser demand, and AI-enhanced ad targeting.",
        "expected_tickers": ["GOOGL"],
        "difficulty": "medium",
    },
    {
        "query": "Describe Amazon's competitive advantages in e-commerce.",
        "query_type": "analytical",
        "ground_truth": "Amazon's competitive advantages include its vast logistics network, Prime membership ecosystem, third-party marketplace, AWS infrastructure, and brand trust.",
        "expected_tickers": ["AMZN"],
        "difficulty": "medium",
    },
    {
        "query": "What factors contributed to Apple's services revenue growth?",
        "query_type": "analytical",
        "ground_truth": "Apple's services revenue growth was driven by the App Store, Apple Music, iCloud, Apple TV+, Apple Pay, and the growing installed base of active devices.",
        "expected_tickers": ["AAPL"],
        "difficulty": "medium",
    },
    {
        "query": "Analyze Microsoft's acquisition strategy and its impact on revenue.",
        "query_type": "analytical",
        "ground_truth": "Microsoft's acquisitions including LinkedIn, Nuance, and Activision Blizzard have expanded its presence in social networking, healthcare AI, and gaming.",
        "expected_tickers": ["MSFT"],
        "difficulty": "hard",
    },
    {
        "query": "What are Tesla's key operational challenges?",
        "query_type": "analytical",
        "ground_truth": "Tesla faces challenges including production scaling, supply chain constraints, regulatory compliance across markets, labor issues, and competition from established automakers.",
        "expected_tickers": ["TSLA"],
        "difficulty": "medium",
    },
    {
        "query": "Explain Alphabet's approach to artificial intelligence.",
        "query_type": "analytical",
        "ground_truth": "Alphabet's AI strategy spans Google DeepMind research, integration of AI into Search/Cloud/Workspace products, and development of models like Gemini.",
        "expected_tickers": ["GOOGL"],
        "difficulty": "medium",
    },
    {
        "query": "What is Amazon's strategy for international expansion?",
        "query_type": "analytical",
        "ground_truth": "Amazon's international strategy involves expanding its marketplace, logistics infrastructure, and AWS presence into emerging markets while adapting to local regulations.",
        "expected_tickers": ["AMZN"],
        "difficulty": "hard",
    },
    {
        "query": "Summarize Apple's environmental sustainability commitments.",
        "query_type": "analytical",
        "ground_truth": "Apple has committed to carbon neutrality across its entire supply chain by 2030, using recycled materials, renewable energy, and sustainable packaging.",
        "expected_tickers": ["AAPL"],
        "difficulty": "medium",
    },
    {
        "query": "What regulatory risks does Alphabet face?",
        "query_type": "analytical",
        "ground_truth": "Alphabet faces antitrust investigations, data privacy regulations (GDPR, CCPA), content moderation requirements, and potential search monopoly breakup.",
        "expected_tickers": ["GOOGL"],
        "difficulty": "medium",
    },
    {
        "query": "Explain the key drivers behind Amazon's profitability improvement.",
        "query_type": "analytical",
        "ground_truth": "Amazon's profitability improved due to AWS growth, advertising revenue expansion, cost optimization in logistics, and improved retail margins.",
        "expected_tickers": ["AMZN"],
        "difficulty": "hard",
    },
    {
        "query": "What is Microsoft's gaming strategy?",
        "query_type": "analytical",
        "ground_truth": "Microsoft's gaming strategy centers on Xbox Game Pass subscription model, cloud gaming via xCloud, the Activision Blizzard acquisition, and first-party studio investments.",
        "expected_tickers": ["MSFT"],
        "difficulty": "medium",
    },
    {
        "query": "Describe Tesla's approach to autonomous driving technology.",
        "query_type": "analytical",
        "ground_truth": "Tesla pursues a vision-only approach to autonomous driving with its Full Self-Driving (FSD) system, using neural networks trained on fleet data rather than LiDAR.",
        "expected_tickers": ["TSLA"],
        "difficulty": "hard",
    },
    
    # ── COMPARATIVE (10) ──
    {
        "query": "Compare Apple and Microsoft's revenue growth over the past 3 years.",
        "query_type": "comparative",
        "ground_truth": "Both Apple and Microsoft have shown strong revenue growth, with Microsoft growing faster due to cloud computing while Apple's growth moderated after the pandemic peak.",
        "expected_tickers": ["AAPL", "MSFT"],
        "difficulty": "medium",
    },
    {
        "query": "How do Tesla and Amazon differ in their R&D spending?",
        "query_type": "comparative",
        "ground_truth": "Amazon significantly outspends Tesla on R&D in absolute terms, but Tesla's R&D as a percentage of revenue is higher, reflecting its technology-intensive business model.",
        "expected_tickers": ["TSLA", "AMZN"],
        "difficulty": "medium",
    },
    {
        "query": "Compare the risk factors of Apple vs Alphabet.",
        "query_type": "comparative",
        "ground_truth": "Apple faces hardware supply chain and product concentration risks, while Alphabet faces regulatory/antitrust and advertising market risks. Both face competition and privacy regulation risks.",
        "expected_tickers": ["AAPL", "GOOGL"],
        "difficulty": "hard",
    },
    {
        "query": "Which company has higher operating margins: Microsoft or Amazon?",
        "query_type": "comparative",
        "ground_truth": "Microsoft has significantly higher overall operating margins (~40%) compared to Amazon (~5-8% overall), though AWS individually has margins closer to 25-30%.",
        "expected_tickers": ["MSFT", "AMZN"],
        "difficulty": "medium",
    },
    {
        "query": "Compare Google Cloud and AWS in terms of revenue and growth rate.",
        "query_type": "comparative",
        "ground_truth": "AWS leads in cloud revenue (~$90B) vs Google Cloud (~$33B), but Google Cloud has been growing faster in percentage terms as it captures market share.",
        "expected_tickers": ["GOOGL", "AMZN"],
        "difficulty": "hard",
    },
    {
        "query": "How do Apple and Tesla's gross margins compare?",
        "query_type": "comparative",
        "ground_truth": "Apple maintains higher gross margins (~44%) compared to Tesla's automotive gross margins (~18-25%), reflecting Apple's premium pricing power and software/services mix.",
        "expected_tickers": ["AAPL", "TSLA"],
        "difficulty": "medium",
    },
    {
        "query": "Compare Microsoft and Alphabet's approach to AI investments.",
        "query_type": "comparative",
        "ground_truth": "Microsoft invested heavily via OpenAI partnership and Copilot integration, while Alphabet invested through DeepMind and Gemini. Both are integrating AI across their product suites.",
        "expected_tickers": ["MSFT", "GOOGL"],
        "difficulty": "hard",
    },
    {
        "query": "Which has more international revenue: Apple or Amazon?",
        "query_type": "comparative",
        "ground_truth": "Apple generates a larger share of revenue internationally (~58%) compared to Amazon (~28%), reflecting Apple's strong global hardware brand presence.",
        "expected_tickers": ["AAPL", "AMZN"],
        "difficulty": "medium",
    },
    {
        "query": "Compare Tesla and Microsoft's capital expenditure trends.",
        "query_type": "comparative",
        "ground_truth": "Both companies have increased capex significantly, with Tesla investing in Gigafactories and Microsoft investing in cloud data centers and AI infrastructure.",
        "expected_tickers": ["TSLA", "MSFT"],
        "difficulty": "hard",
    },
    {
        "query": "How do the employee counts of these five companies compare?",
        "query_type": "comparative",
        "ground_truth": "Amazon has the most employees (~1.5M), followed by Alphabet (~182K), Microsoft (~221K), Apple (~164K), and Tesla (~140K).",
        "expected_tickers": ["AAPL", "MSFT", "GOOGL", "TSLA", "AMZN"],
        "difficulty": "easy",
    },
    
    # ── AMBIGUOUS (5) ──
    {
        "query": "Tell me about Tesla.",
        "query_type": "ambiguous",
        "ground_truth": "This query is too vague. The system should suggest specific questions about Tesla's financials, products, risks, or strategy.",
        "expected_tickers": ["TSLA"],
        "difficulty": "easy",
    },
    {
        "query": "Apple info",
        "query_type": "ambiguous",
        "ground_truth": "This query is too vague. The system should suggest specific questions about Apple's revenue, products, margins, or risk factors.",
        "expected_tickers": ["AAPL"],
        "difficulty": "easy",
    },
    {
        "query": "What about the market?",
        "query_type": "ambiguous",
        "ground_truth": "This query is ambiguous — 'market' could refer to stock market, market share, market cap, addressable market, etc. System should ask for clarification.",
        "expected_tickers": [],
        "difficulty": "easy",
    },
    {
        "query": "How are things going?",
        "query_type": "ambiguous",
        "ground_truth": "This query is too vague for a financial document search system. System should suggest specific financial questions.",
        "expected_tickers": [],
        "difficulty": "easy",
    },
    {
        "query": "Revenue trends",
        "query_type": "ambiguous",
        "ground_truth": "This query lacks specificity — which company? Which time period? System should ask for clarification and suggest specific queries.",
        "expected_tickers": [],
        "difficulty": "easy",
    },
]


def get_eval_dataset() -> list[dict]:
    """Return the full evaluation dataset."""
    return EVAL_DATASET


def get_eval_by_type(query_type: str) -> list[dict]:
    """Return evaluation queries filtered by type."""
    return [q for q in EVAL_DATASET if q["query_type"] == query_type]


def get_eval_stats() -> dict:
    """Return statistics about the evaluation dataset."""
    from collections import Counter
    types = Counter(q["query_type"] for q in EVAL_DATASET)
    difficulties = Counter(q["difficulty"] for q in EVAL_DATASET)
    return {
        "total": len(EVAL_DATASET),
        "by_type": dict(types),
        "by_difficulty": dict(difficulties),
    }
