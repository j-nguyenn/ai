import asyncio
import os
import sys
from langchain_mcp_adapters.client import MultiServerMCPClient  
from langchain.agents import create_agent
from common.config import model

HERE = os.path.dirname(os.path.abspath(__file__))

async def main():
    client = MultiServerMCPClient(
        {
            "math": {
                "transport": "stdio",  # Local subprocess communication
                "command": sys.executable,
                # Absolute path to your math_server.py file
                "args": [os.path.join(HERE, "math_server.py")],
            },
            # "weather": {
            #     "transport": "http",  # HTTP-based remote server
            #     # Ensure you start your weather server on port 8000
            #     "url": "http://localhost:8000/mcp",
            # }
        }
    )

    tools = await client.get_tools()
    
    agent = create_agent(
        model,
        tools  
    )
    math_response = await agent.ainvoke(
        {"messages": [{"role": "user", "content": "what's (3 + 5) x 12?"}]}
    )
    # weather_response = await agent.ainvoke(
    #     {"messages": [{"role": "user", "content": "what is the weather in nyc?"}]}
    # )
    print(math_response)
    # print(weather_response)

if __name__ == "__main__":
    asyncio.run(main())