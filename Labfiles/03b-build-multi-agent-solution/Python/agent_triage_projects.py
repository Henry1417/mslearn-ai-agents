import os
from dotenv import load_dotenv

from azure.ai.projects import AIProjectClient
from azure.ai.projects.models import PromptAgentDefinition
from azure.identity import DefaultAzureCredential


def extract_response_text(response) -> str:
    text = getattr(response, "output_text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()

    chunks = []
    for item in getattr(response, "output", []) or []:
        if getattr(item, "type", None) != "message":
            continue
        for block in getattr(item, "content", []) or []:
            value = getattr(block, "text", None)
            if isinstance(value, str) and value.strip():
                chunks.append(value.strip())
                continue
            if value is not None and hasattr(value, "value"):
                nested = str(value.value).strip()
                if nested:
                    chunks.append(nested)

    return "\n".join(chunks).strip() or "[No text output returned]"


def run_agent_once(openai_client, agent_name: str, prompt: str) -> str:
    conversation = openai_client.conversations.create()
    response = openai_client.responses.create(
        conversation=conversation.id,
        input=prompt,
        extra_body={
            "agent_reference": {
                "name": agent_name,
                "type": "agent_reference",
            }
        },
    )
    return extract_response_text(response)


def create_prompt_agent(project_client, agent_name: str, model: str, instructions: str):
    return project_client.agents.create_version(
        agent_name=agent_name,
        definition=PromptAgentDefinition(
            model=model,
            instructions=instructions,
        ),
    )


def main():
    load_dotenv()
    project_endpoint = os.getenv("PROJECT_ENDPOINT")
    model_deployment = os.getenv("MODEL_DEPLOYMENT_NAME")

    if not project_endpoint:
        raise ValueError("Missing PROJECT_ENDPOINT in environment.")
    if not model_deployment:
        raise ValueError("Missing MODEL_DEPLOYMENT_NAME in environment.")

    credential = DefaultAzureCredential(
        exclude_environment_credential=True,
        exclude_managed_identity_credential=True,
    )

    with AIProjectClient(endpoint=project_endpoint, credential=credential) as project_client:
        openai_client = project_client.get_openai_client()

        priority_agent = create_prompt_agent(
            project_client=project_client,
            agent_name="priority-agent",
            model=model_deployment,
            instructions=(
                "Assess how urgent a support ticket is.\n"
                "Respond with High, Medium, or Low and one short reason."
            ),
        )

        team_agent = create_prompt_agent(
            project_client=project_client,
            agent_name="team-agent",
            model=model_deployment,
            instructions=(
                "Decide the best owner team for a support ticket.\n"
                "Choose one: Frontend, Backend, Infrastructure, Marketing.\n"
                "Respond with the team and one short reason."
            ),
        )

        effort_agent = create_prompt_agent(
            project_client=project_client,
            agent_name="effort-agent",
            model=model_deployment,
            instructions=(
                "Estimate delivery effort for a support ticket.\n"
                "Choose one: Small (<=1 day), Medium (2-3 days), Large (multi-day/cross-team).\n"
                "Respond with the effort and one short reason."
            ),
        )

        triage_agent = create_prompt_agent(
            project_client=project_client,
            agent_name="triage-agent",
            model=model_deployment,
            instructions=(
                "You are a triage coordinator. You will receive the ticket plus specialist outputs "
                "for priority, owner team, and effort.\n"
                "Return a concise final triage with exactly these lines:\n"
                "Priority: <value>\n"
                "Team: <value>\n"
                "Effort: <value>\n"
                "Reason: <one short paragraph>"
            ),
        )

        prompt = input("\nWhat's the support problem you need to resolve?: ").strip()
        if not prompt:
            raise ValueError("A support problem is required.")

        print("\nRunning specialist agents...")
        priority_result = run_agent_once(openai_client, priority_agent.name, prompt)
        team_result = run_agent_once(openai_client, team_agent.name, prompt)
        effort_result = run_agent_once(openai_client, effort_agent.name, prompt)

        synthesis_prompt = (
            f"Support ticket:\n{prompt}\n\n"
            f"Priority specialist output:\n{priority_result}\n\n"
            f"Team specialist output:\n{team_result}\n\n"
            f"Effort specialist output:\n{effort_result}\n\n"
            "Generate the final triage."
        )

        print("Building final triage...")
        triage_result = run_agent_once(openai_client, triage_agent.name, synthesis_prompt)

        print("\n--- Specialist outputs ---")
        print(f"Priority: {priority_result}")
        print(f"Team: {team_result}")
        print(f"Effort: {effort_result}")

        print("\n--- Final triage ---")
        print(triage_result)

        # Optional cleanup (uncomment if you want ephemeral agents):
        project_client.agents.delete_version(priority_agent.name, priority_agent.version)
        project_client.agents.delete_version(team_agent.name, team_agent.version)
        project_client.agents.delete_version(effort_agent.name, effort_agent.version)
        project_client.agents.delete_version(triage_agent.name, triage_agent.version)


if __name__ == "__main__":
    main()
