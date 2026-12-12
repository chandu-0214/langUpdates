import datetime
import os
import re
from turtle import st
from turtle import st
from dotenv import load_dotenv
from langchain.messages import AIMessage, HumanMessage, SystemMessage
from langchain_classic import memory
from langchain_classic.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain.messages import SystemMessage, AIMessage, HumanMessage
from typing import Annotated, Any, Dict, TypedDict, Literal, List
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.graph.message import add_messages
from langchain_tavily import TavilySearch
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command, interrupt
from langchain_core.tools import tool


load_dotenv()


# --------------------------------------------------
# 1. STATE DEFINITION
# --------------------------------------------------

class SupervisorState(MessagesState):
    current_task: str
    next_agent: str
    research_data: str
    analysis_data: str
    final_report: str
    task_complete: bool


# --------------------------------------------------
# 2. LLM CONFIGURATION
# --------------------------------------------------

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    max_tokens=2048,
)


def ensure_complete_response(response: AIMessage) -> AIMessage:
    if response.response_metadata.get("finish_reason") == "length":
        raise RuntimeError(
            "The model response reached its output token limit. "
            "Try a narrower topic or split it into smaller tasks."
        )
    return response


# --------------------------------------------------
# 3. SUPERVISOR CHAIN
# --------------------------------------------------

def create_supervisor_chain():
    supervisor_prompt = ChatPromptTemplate.from_messages([
        ("system", """
        You are an intelligent supervisor responsible for managing
        a multi-agent workflow.

        You manage the following agents:

        1. Researcher:
        Gathers relevant information and facts.

        2. Analyst:
        Analyzes the research findings and provides insights.

        3. Writer:
        Creates the final report using research and analysis.

        Your responsibility is to decide which agent should execute next.

        CURRENT WORKFLOW STATE:

        Research Data Available: {has_research_data}

        Analysis Data Available: {has_analysis_data}

        Final Report Available: {has_final_report}

        RESEARCH DATA:
        {research_data}

        ANALYSIS DATA:
        {analysis_data}

        FINAL REPORT:
        {final_report}

        DECISION RULES:

        1. If research data is not available, select researcher.

        2. If research data is available but analysis data
        is not available, select analyst.

        3. If research and analysis data are available
        but the final report is not available, select writer.

        4. If the final report is already available, select DONE.

        IMPORTANT:
        - Never select researcher if research data already exists.
        - Never select analyst if analysis data already exists.
        - Never select writer before research and analysis are complete.
        - Respond with ONLY one word:
        researcher, analyst, writer, or DONE.
        """),

        ("human", "Original user task: {task}")
    ])
    return supervisor_prompt | llm


# --------------------------------------------------
# 4. SUPERVISOR AGENT
# --------------------------------------------------

def supervisor_agent(state: SupervisorState):

    # Always preserve the original task
    task = state.get("current_task", "")

    if not task:
        task = next(
            (
                str(message.content)
                for message in state["messages"]
                if isinstance(message, HumanMessage)
            ),
            "No task provided"
        )

    # Check workflow progress
    research_data = state.get("research_data", "")
    analysis_data = state.get("analysis_data", "")
    final_report = state.get("final_report", "")

    has_research_data = bool(research_data)
    has_analysis_data = bool(analysis_data)
    has_final_report = bool(final_report)

    # Create supervisor chain
    supervisor_chain = create_supervisor_chain()

    # Ask LLM to decide the next agent
    decision = supervisor_chain.invoke({
        "task": task,
        "has_research_data": has_research_data,
        "has_analysis_data": has_analysis_data,
        "has_final_report": has_final_report,
        "research_data": research_data[:3000],
        "analysis_data": analysis_data[:3000],
        "final_report": final_report[:1000]
    })

    decision_text = ensure_complete_response(decision).content.strip().lower()

    print("\nSupervisor LLM Decision:", decision_text)

    # Extract the agent name from the LLM response
    match = re.search(
        r"\b(researcher|analyst|writer|done)\b",
        decision_text
    )

    llm_decision = match.group(1) if match else ""

    # Determine which agents are currently eligible
    if has_final_report:
        allowed_decisions = ["done"]
        fallback_decision = "done"

    elif not has_research_data:
        allowed_decisions = ["researcher"]
        fallback_decision = "researcher"

    elif not has_analysis_data:
        allowed_decisions = ["analyst"]
        fallback_decision = "analyst"

    else:
        allowed_decisions = ["writer"]
        fallback_decision = "writer"

    # Validate LLM decision to prevent repeated execution
    if llm_decision in allowed_decisions:
        next_agent = llm_decision
    else:
        print(
            "Invalid or unexpected supervisor decision. "
            "Using the next eligible agent."
        )
        next_agent = fallback_decision

    print("Next Agent:", next_agent)

    if next_agent == "done":
        supervisor_message = (
            "Supervisor: All agents have completed their tasks."
        )
    else:
        supervisor_message = (
            f"Supervisor: Assigning the next task to {next_agent}."
        )
    return {
        "messages": [
            AIMessage(content=supervisor_message)
        ],
        "current_task": task,
        "next_agent": next_agent
    }


# --------------------------------------------------
# 5. RESEARCHER AGENT
# --------------------------------------------------

def researcher_agent(state: SupervisorState):

    task = state.get("current_task", "")

    research_prompt = f"""
        You are a professional researcher agent.

        Your task:

        {task}

        Gather accurate research findings.

        Include:

        1. Key facts and figures.
        2. Relevant background information.
        3. Important trends and patterns.
        4. Statistics and data points.
        5. Notable examples and case studies.

        Provide at most 250 words in short bullet points.
        Prioritize the most relevant findings for the analyst; omit repetition
        and examples that do not add essential information.
        """

    print("\nResearcher: Starting research...")

    research_response = llm.invoke([
        HumanMessage(content=research_prompt)
    ])
    research_data = ensure_complete_response(research_response).content.strip()
    print("Researcher: Research completed.")
    return {
        "messages": [
            AIMessage(
                content=f"Researcher: Completed research on '{task}'."
            )
        ],
        "research_data": research_data
    }

# --------------------------------------------------
# 6. ANALYST AGENT
# --------------------------------------------------

def analyst_agent(state: SupervisorState):
    task = state.get("current_task", "")
    research_data = state.get("research_data", "")
    analysis_prompt = f"""
        You are a professional analyst agent.

        Task:

        {task}

        Research Data:

        {research_data}

        Analyze the research findings and provide meaningful insights.

        Include:

        1. Key insights and interpretations.
        2. Implications and potential impacts.
        3. Advantages and disadvantages.
        4. Risks and challenges.
        5. Recommendations and actionable steps.

        Provide at most 250 words in short bullet points.
        Prioritize the most relevant insights and recommendations; do not
        repeat the research findings.
        """

    print("\nAnalyst: Starting analysis...")

    analysis_response = llm.invoke([
        HumanMessage(content=analysis_prompt)
    ])

    analysis_data = ensure_complete_response(analysis_response).content.strip()

    print("Analyst: Analysis completed.")

    return {

        "messages": [
            AIMessage(
                content=f"Analyst: Completed analysis on '{task}'."
            )
        ],

        "analysis_data": analysis_data

    }


# --------------------------------------------------
# 7. WRITER AGENT
# --------------------------------------------------

def writer_agent(state: SupervisorState):

    task = state.get("current_task", "")

    research_data = state.get("research_data", "")

    analysis_data = state.get("analysis_data", "")

    writing_prompt = f"""
        You are a professional report writer.

        Your responsibility is to generate the final report
        using the research and analysis provided.

        TASK:

        {task}

        RESEARCH DATA:

        {research_data}

        ANALYSIS DATA:

        {analysis_data}

        Create a well-structured professional report containing:

        1. Introduction
        2. Research Findings
        3. Analysis and Insights
        4. Risks and Challenges
        5. Recommendations
        6. Conclusion

        Use at most 400 words total. Keep each section brief, prioritize the
        most important findings and recommendations, and avoid repetition.
        """

    print("\nWriter: Generating final report...")

    report_response = llm.invoke([
        HumanMessage(content=writing_prompt)
    ])

    report_content = ensure_complete_response(report_response).content.strip()

    final_report = f"""
        FINAL REPORT {'=' * 50}

        Generated:
        {datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

        Topic:
        {task}

        {report_content}

        {'=' * 50}

        Report compiled by multi-agent system powered by Groq.
        """

    print("Writer: Final report generated.")

    return {

        "messages": [
            AIMessage(
                content="Writer: Final report completed successfully."
            )
        ],

        "final_report": final_report,

        "task_complete": True

    }


# --------------------------------------------------
# 8. ROUTER FUNCTION
# --------------------------------------------------

def router_function(
    state: SupervisorState
) -> Literal["researcher", "analyst", "writer", "end"]:

    next_agent = state.get("next_agent", "end")

    if state.get("task_complete", False):
        return "end"

    if next_agent in [
        "researcher",
        "analyst",
        "writer"
    ]:
        return next_agent

    return "end"


# --------------------------------------------------
# 9. CREATE LANGGRAPH WORKFLOW
# --------------------------------------------------

workflow = StateGraph(SupervisorState)


# Add nodes
workflow.add_node("supervisor", supervisor_agent)
workflow.add_node("researcher", researcher_agent)
workflow.add_node("analyst", analyst_agent)
workflow.add_node("writer", writer_agent)

# Entry point
workflow.add_edge(START, "supervisor")

# Supervisor conditional routing
workflow.add_conditional_edges(

    "supervisor",
    router_function,
    {
        "researcher": "researcher",
        "analyst": "analyst",
        "writer": "writer",
        "end": END
    }
)

# Researcher returns to supervisor
workflow.add_edge(
    "researcher",
    "supervisor"
)

# Analyst returns to supervisor
workflow.add_edge(
    "analyst",
    "supervisor"
)

# Writer completes the workflow
workflow.add_edge(
    "writer",
    END
)

# --------------------------------------------------
# 10. COMPILE GRAPH
# --------------------------------------------------

graph = workflow.compile()


# --------------------------------------------------
# 11. DISPLAY MERMAID GRAPH
# --------------------------------------------------

print("\n========== WORKFLOW GRAPH ==========\n")

mermaid_code = graph.get_graph().draw_mermaid()

print(mermaid_code)


# --------------------------------------------------
# 12. EXECUTE WORKFLOW
# --------------------------------------------------

if __name__ == "__main__":

    user_task = input("\nEnter your task: ")

    initial_state = {

        "messages": [
            HumanMessage(content=user_task)
        ],
        "current_task": "",
        "next_agent": "researcher",
        "research_data": "",
        "analysis_data": "",
        "final_report": "",
        "task_complete": False
    }

    final_state = graph.invoke(initial_state)


    # Display conversation history
    print("\n========== AGENT EXECUTION HISTORY ==========\n")

    for message in final_state["messages"]:

        message.pretty_print()


    # Display final report
    print("\n========== FINAL REPORT ==========\n")

    print(final_state.get("final_report", "No report generated."))



    print("\n========== END OF EXECUTION ==========\n")
















































































# ## state Definition
# class SupervisorState(TypedDict):
#     """State definition for the supervisor agent."""
#     next_agent: str
#     task_assignments: Dict[str, List[str]] = {} # Mapping of agent names to their assigned tasks
#     agent_outputs: Dict[str, Any] = {} # Mapping of agent names to their outputs
#     iteration_count: int = 0 # Number of iterations the workflow has gone through
#     max_iterations: int = 10 # Maximum number of iterations allowed for the workflow
#     final_report: str = "" # Final output of the workflow
#     research_data: str = "" # Data collected during the research phase
#     analysis_data: str = "" # Data collected during the analysis phase
#     task_complete: bool = False # Whether the current task is complete
#     current_task: str = "" # The task currently being worked on
#     messages:Annotated[list,add_messages]



# ## define llm
# llm = ChatGroq(
#     model="openai/gpt-oss-120b"
# )

# ## create a supervisor chain
# def create_supervisor_chain():
#     """Create the supervisor chain for managing the workflow."""
#     supervisor_prompt = ChatPromptTemplate.from_messages([
#         SystemMessage(content="""You are a supervisor agent responsible for managing the workflow of multiple agents.
#         The agents under your supervision are:
#         1. Researcher - Gather information and data relevant to the task.
#         2. Analyst - Analyze the gathered information and provide insights.
#         3. Writer - Compile the findings into a coherent report.
#         Your task is to assign tasks, monitor progress, and ensure that the overall objective is achieved efficiently.
#         Based on the current state of the workflow, you should decide which agent to assign the next task to, what the task should be, and how to monitor the progress of the agents.
#         if the task is complete, respond with DONE.
        
#         current state:
#         - Has Research data : {research_data}
#         - Has Analysis data : {analysis_data}
#         - Has Writer data : {final_report}
        
#         Respond with ONLY the agent name (researcher, analyst, writer) or DONE if the task is complete.
#         """),
#         HumanMessage(content="{task}")
#     ])
#     return supervisor_prompt | llm


# # create supervisor agent

# def supervisor_agent(state: SupervisorState) -> Dict:
#     """Supervisor agent that manages and decides the next steps in the workflow of multiple agents."""
#     messages = state["messages"]
#     task = messages[-1].content if messages else "No task"

#     # check whats been competed
#     has_research_data = bool(state.get("research_data",""))
#     has_analysis_data = bool(state.get("analysis_data",""))
#     has_final_report = bool(state.get("final_report",""))
#     supervisor_chain = create_supervisor_chain()
#     decision = supervisor_chain.invoke({
#         "task": task,
#         "research_data": has_research_data,
#         "analysis_data": has_analysis_data,
#         "final_report": has_final_report
#     })
#     #parse the decision from the supervisor chain
#     decision_text = decision.content.strip().lower()
#     print(decision_text)

#     # determin the Next agen

#     # if "done" in decision_text or has_final_report:
#     #     next_agent = "end"
#     #     supervisor_message = "All the agents have completed their tasks. The task is complete."
#     # elif "researcher" in decision_text or not has_research_data:
#     #     next_agent = "researcher"
#     #     supervisor_message = "Assigning the next task to the researcher."
#     # elif "analyst" in decision_text or not has_analysis_data:
#     #     next_agent = "analyst"
#     #     supervisor_message = "Assigning the next task to the analyst."
#     # elif "writer" in decision_text or not has_final_report:
#     #     next_agent = "writer"
#     #     supervisor_message = "Assigning the next task to the writer."
#     # else:
#     #     next_agent = "end"
#     #     supervisor_message = "No valid agent was specified. Ending the workflow."
    
#     if "done" in decision_text or has_final_report:
#         next_agent = "end"
#         supervisor_message = "All the agents have completed their tasks. The task is complete."
#     elif "researcher" in decision_text and not has_research_data:
#         next_agent = "researcher"
#         supervisor_message = "Assigning the next task to the researcher."
#     elif "analyst" in decision_text and has_research_data and not has_analysis_data:
#         next_agent = "analyst"
#         supervisor_message = "Assigning the next task to the analyst."
#     elif "writer" in decision_text and has_research_data and has_analysis_data:
#         next_agent = "writer"
#         supervisor_message = "Assigning the next task to the writer."
#     else:
#         next_agent = "end"
#         supervisor_message = "No valid agent was specified. Ending the workflow."
        
#     return {
#         "messages": [AIMessage(content=supervisor_message)],
#         "next_agent": next_agent,
#         "current_task": task
#     }

# # writer agent
# def writer_agent(state: SupervisorState) -> Dict:
#     """Writer agent that generates the final report based on research and analysis data."""
#     research_data = state.get("research_data", "")
#     analysis_data = state.get("analysis_data", "")
#     task = state.get("current_task", "")

#     # Here you would implement the logic for the writer agent to generate the final report
#     writting_prompt = f"""
#     You are a Professional writer agent tasked with generating the final report based on the provided research and analysis data.

#     Task: {task}

#     Research Data: {research_data}

#     Analysis Data: {analysis_data}

#     Create a well structured final report with :
#     1. Introduction
#     2. Research Findings
#     3. Analysis and Insights
#     4. Conclusion
#     Keep it professional and concise.
#     """

#     # get report from LLM
#     report_response = llm.invoke([HumanMessage(content=writting_prompt)])
#     final_report = report_response.content.strip()
#     final_report = f"""
#     FINAL REPORT {'=' * 50}
#     Generate : {datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
#     Topic: {task}
#     {final_report}
#     {'=' * 50}
#     Report compiled by multi-agent system powered by Groq
#     """

#     return {
#         "messages": [AIMessage(content="Writer : Report completed ! See below for the Full Report.")],
#         "final_report": final_report,
#         "next_agent": "supervisor",
#         "task_completed": True
#     }


# # Researcher agent
# def researcher_agent(state: SupervisorState) -> Dict:
#     """Researcher agent that gathers relevant information based on the task."""
#     task = state.get("current_task", "")

#     # Here you would implement the logic for the researcher agent to gather information
#     research_prompt = f"""
#     You are a Professional researcher agent tasked with gathering relevant information based on the provided task.

#     Task: {task}

#     Provide detailed and accurate research findings that can be used for further analysis.
#     Include :
#     1. Key facts and figures
#     2. Relevant background information
#     3. Important trends and patterns and statistics and data points
#     4. Notable examples and case studies

#     Be concise but thorough in your findings.
#     """

#     # get research data from LLM
#     research_response = llm.invoke([HumanMessage(content=research_prompt)])
#     research_data = research_response.content.strip()

#     return {
#         "messages": [AIMessage(content=f"Researcher : I have completed the research on '{task}'.")],
#         "research_data": research_data,
#         "next_agent": "supervisor",
#     }

# # Analyst agent
# def analyst_agent(state: SupervisorState) -> Dict:
#     """Analyst agent that analyzes the research data based on the task."""
#     task = state.get("current_task", "")
#     research_data = state.get("research_data", "")

#     # Here you would implement the logic for the analyst agent to analyze the research data
#     analysis_prompt = f"""
#     You are a Professional analyst agent tasked with analyzing the provided research data based on the task.

#     Task: {task}

#     Research Data: {research_data}

#     Provide detailed and insightful analysis that can be used for further decision-making.
#     Include :
#     1. Key insights and interpretations
#     2. Implications and potential impacts
#     3. Recommendations and actionable steps

#     Be concise but thorough in your analysis.
#     """

#     # get analysis data from LLM
#     analysis_response = llm.invoke([HumanMessage(content=analysis_prompt)])
#     analysis_data = analysis_response.content.strip()

#     return {
#         "messages": [AIMessage(content=f"Analyst : I have completed the analysis on '{task}'.")],
#         "analysis_data": analysis_data,
#         "next_agent": "supervisor",
#     }


# # Router Function
# def router_function(state: SupervisorState) -> Literal["researcher", "analyst", "supervisor","__end__"]:
#     """Router function that determines the next agent to handle the task based on the current state."""
#     next_agent = state.get("next_agent", "supervisor")
#     if next_agent == "end" or state.get("task_completed", False):
#         return END
#     elif next_agent in ["researcher", "analyst","supervisor","writer"]:
#         return next_agent

#     return "supervisor"


# # create workflow
# workflow = StateGraph(SupervisorState)

# # add Nodes
# workflow.add_node("researcher", researcher_agent)
# workflow.add_node("analyst", analyst_agent)
# workflow.add_node("supervisor", supervisor_agent)
# workflow.add_node("writer", writer_agent)

# # set entry point
# workflow.set_entry_point("supervisor")

# # add routing

# for node in ["researcher", "analyst", "supervisor", "writer"]:
#     workflow.add_conditional_edges(
#         node, 
#         router_function,
#         {
#             "researcher": "researcher",
#             "analyst": "analyst",
#             "supervisor": "supervisor",
#             "writer": "writer",
#             END: END
#         }
#         )

# graph = workflow.compile()
# # mermaid_code = graph.get_graph().draw_mermaid()
# # print(mermaid_code)

# final_state = graph.invoke({"messages": [HumanMessage(content="what are the benefits and risks of AI in healthcare? ")]})
# for m in final_state["messages"]:
#     m.pretty_print()