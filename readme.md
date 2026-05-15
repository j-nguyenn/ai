## installation

```
pip install requirements.txt

cd frontend/agent-app
npm install
```

## start the UI

```
cd frontend/agent-app
npm run dev
```

## start the server

```
langgraph dev
```

### How do they work together

Deep Agents is an agent harness: planning, subagents, filesystem tools, and context management on top of LangGraph.
LangChain is the agent framework: abstractions and integrations for models, tools, and agent loops.
LangGraph is the orchestration runtime: durable execution, streaming, human-in-the-loop, and persistence.
LangSmith is the platform for tracing, evaluation, prompts, and deployment across frameworks.
LangSmith Fleet is the no-code agent builder for templates, integrations, and routine automation.

#### Langgraph

When you build an agent with LangGraph, you will first break it apart into discrete steps called nodes. Then, you will describe the different decisions and transitions from each of your nodes. Finally, you connect nodes together through a shared state that each node can read from and write to.