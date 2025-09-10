from langgraph.graph import StateGraph
from pydantic import BaseModel
from .basic_rag import BasicRAG

class AgenticState(BaseModel):
    question: str
    context: str = ""
    answer: str = ""
    source: str = ""  # which node/tool produced the context
    confidence: float = 1.0

def retrieve_node_docs(state: AgenticState, rag: BasicRAG, verbose=False):
    if verbose:
        print(f"[AgenticRAG] [docs] Entering 'retrieve' node with question: {state.question}")
    state.context = rag.answer(state.question, top_k=rag.top_k)
    state.source = "docs"
    if verbose:
        print(f"[AgenticRAG] [docs] Retrieved context: {state.context[:200]}...")
    return state

def retrieve_node_web(state: AgenticState, rag: BasicRAG, verbose=False):
    if verbose:
        print(f"[AgenticRAG] [web] Entering 'retrieve' node with question: {state.question}")
    # Simulate web search (in real use, call API)
    state.context = f"Web search result for: {state.question}"
    state.source = "web"
    if verbose:
        print(f"[AgenticRAG] [web] Retrieved context: {state.context[:200]}...")
    return state

def tool_node(state: AgenticState, verbose=False):
    if verbose:
        print(f"[AgenticRAG] [tool] Entering tool node for question: {state.question}")
    # Simulate tool use (e.g., calculator, API)
    state.context = f"Tool result for: {state.question}"
    state.source = "tool"
    if verbose:
        print(f"[AgenticRAG] [tool] Tool output: {state.context[:200]}...")
    return state

def synthesize_node(state: AgenticState, rag: BasicRAG, verbose=False):
    if verbose:
        print(f"[AgenticRAG] Entering 'synthesize' node with context: {state.context[:200]}...")
    # Simulate LLM synthesis (in real use, call LLM)
    state.answer = f"Synthesized answer: {state.context}"
    if verbose:
        print(f"[AgenticRAG] Synthesized answer: {state.answer[:200]}...")
    return state
def evaluate_node(state: AgenticState, verbose=False):
    if verbose:
        print(f"[AgenticRAG] Entering 'evaluate' node. Confidence: {state.confidence}")
    # Simulate evaluation (in real use, use LLM or scoring)
    if "Web search result" in state.context:
        state.confidence = 0.6
    elif "Tool result" in state.context:
        state.confidence = 0.7
    else:
        state.confidence = 1.0
    if verbose:
        print(f"[AgenticRAG] Evaluation complete. Confidence: {state.confidence}")
    return state

# Build a simple agentic graph
class AgenticRAG:
    """
    AgenticRAG: Agentic Retrieval-Augmented Generation QA module using LangGraph.

    Authors: V S S Anirudh Sharma, GitHub Copilot
    License: MIT

    This module implements agentic RAG orchestration using LangGraph, building on BasicRAG for multi-step QA.
    """

    def __init__(self, config_path: str, chunk_size: int = 120, overlap: int = 40, top_k: int = 10, verbose: bool = False):
        self.rag = BasicRAG(config_path, chunk_size=chunk_size, overlap=overlap, top_k=top_k)
        self.verbose = verbose
        self.graph = StateGraph(AgenticState)
        # Add nodes
        self.graph.add_node("retrieve_docs", lambda state: retrieve_node_docs(state, self.rag, self.verbose))
        self.graph.add_node("retrieve_web", lambda state: retrieve_node_web(state, self.rag, self.verbose))
        self.graph.add_node("tool", lambda state: tool_node(state, self.verbose))
        self.graph.add_node("synthesize", lambda state: synthesize_node(state, self.rag, self.verbose))
        self.graph.add_node("evaluate", lambda state: evaluate_node(state, self.verbose))
        # Conditional routing function
        def route(state):
            q = state.question.lower()
            if "web" in q or "search" in q:
                return "retrieve_web"
            elif "calculate" in q or "tool" in q:
                return "tool"
            else:
                return "retrieve_docs"
        # Entry point
        self.graph.set_entry_point("agentic_entry")
        self.graph.add_node("agentic_entry", lambda state: state)
        # Conditional edge from entry to retrieval/tool
        self.graph.add_conditional_edges("agentic_entry", route, {
            "retrieve_docs": "retrieve_docs",
            "retrieve_web": "retrieve_web",
            "tool": "tool"
        })
        # Retrieval/tool nodes go to synthesize
        self.graph.add_edge("retrieve_docs", "synthesize")
        self.graph.add_edge("retrieve_web", "synthesize")
        self.graph.add_edge("tool", "synthesize")
        # Synthesize goes to evaluate
        self.graph.add_edge("synthesize", "evaluate")
        # Evaluate: if confidence < 0.8, loop back to entry; else finish
        def eval_route(state):
            if state.confidence < 0.8:
                if self.verbose:
                    print("[AgenticRAG] Confidence low, looping for refinement.")
                return "agentic_entry"
            else:
                return "finish"
        self.graph.add_conditional_edges("evaluate", eval_route, {
            "agentic_entry": "agentic_entry",
            "finish": "finish"
        })
        self.graph.set_finish_point("finish")
        self.graph.add_node("finish", lambda state: state)
        self.workflow = self.graph.compile()

    def index_documents(self):
        self.rag.index_documents()

    def run(self, question: str):
        if self.verbose:
            print(f"[AgenticRAG] Starting workflow for question: {question}")
        result = self.workflow.invoke({"question": question})
        if self.verbose:
            print(f"[AgenticRAG] Final answer: {result['answer'][:200]}...")
        return result["answer"]

