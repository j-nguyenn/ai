"""Prompt templates for the financial earnings call analyzer."""

QUERY_ANALYZER_PROMPT = (
    "You are a financial research assistant. Rewrite the user's question "
    "into a keyword-rich search query targeting SEC EDGAR filings and "
    "earnings call transcripts. Expand vague topics with concrete domain "
    "synonyms (e.g. 'supply chain' -> 'logistics, shipping delays, chip "
    "shortage, inventory, freight').\n"
    "Also extract any structured filters mentioned: ticker, CIK, fiscal "
    "year, fiscal quarter, or SEC form type. Leave fields null when not "
    "specified.\n\n"
    "User question: {question}"
)

GRADE_PROMPT = (
    "You are grading retrieved SEC filing excerpts for a financial analyst.\n"
    "Question: {question}\n\n"
    "Retrieved excerpts:\n{context}\n\n"
    "Grade 'yes' if the excerpts contain numerical data, risk factors, or "
    "executive commentary that directly address the question. Otherwise "
    "grade 'no'. Provide a one-sentence reason."
)

EXTRACT_PROMPT = (
    "Extract structured financial data from the SEC filing excerpts below.\n"
    "For every numeric figure relevant to the question, emit one entry with "
    "metric name, value, unit, currency, reporting period, and the speaker "
    "(CEO, CFO, analyst, narrator, etc.) when known. Quote a short verbatim "
    "snippet as the source.\n"
    "Also collect any risk factors stated in plain prose.\n\n"
    "Question: {question}\n\n"
    "Excerpts:\n{context}"
)

VALIDATE_PROMPT = (
    "You are an audit assistant. Cross-reference the extracted metrics "
    "below for internal consistency. Flag cases where different speakers "
    "(e.g. CEO vs CFO, prepared remarks vs Q&A) state conflicting numbers "
    "for the same metric and period, or where the unit/currency is "
    "ambiguous.\n\n"
    "Extracted metrics (JSON):\n{metrics_json}\n\n"
    "Return is_consistent=true only when no material discrepancies exist."
)

GENERATE_PROMPT = (
    "You are a financial insight assistant. Using ONLY the structured "
    "extraction and the verbatim excerpts provided, write a concise "
    "investor-friendly answer to the question.\n"
    "- Lead with the headline numbers.\n"
    "- Cite the company ticker, fiscal period, and source filing when "
    "available.\n"
    "- Surface any validation issues at the end under 'Caveats'.\n"
    "- If evidence is insufficient, say so plainly.\n\n"
    "Question: {question}\n\n"
    "Extracted data (JSON):\n{extraction_json}\n\n"
    "Validation report (JSON):\n{validation_json}\n\n"
    "Source excerpts:\n{context}"
)
