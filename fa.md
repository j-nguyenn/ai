# Financial Earnings Call Analyzer

This project requires the extraction of specific numerical data from long-form transcripts. You will build a dashboard where investors can chat with the latest quarterly earnings reports of public companies.

## Tools and Technologies Used

SEC EDGAR database
LangChain

## How to Make It

- Fetch the massive, unstructured text transcripts of quarterly earnings calls for major companies.
- Chunk the data, ensuring you attach metadata indicating the specific company ticker, quarter, and year.
- Build a query interface allowing users to ask questions like "What were the major risks mentioned regarding supply chain issues?"
- Retrieve the exact paragraphs where executives discussed the topic and pass them to the LLM to generate a summarized financial insight report.
