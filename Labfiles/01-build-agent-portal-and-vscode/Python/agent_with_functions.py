import os
from dotenv import load_dotenv
from azure.ai.projects import AIProjectClient
from azure.identity import DefaultAzureCredential
import base64
from pathlib import Path

load_dotenv()

def save_image(image_data, filename):
    """Save base64 image data to a file."""
    output_dir = Path("agent_outputs")
    output_dir.mkdir(exist_ok=True)
    
    filepath = output_dir / filename
    print(f"filepath: {filepath}")
    
    # Decode and save the image
    image_bytes = base64.b64decode(image_data)
    with open(filepath, 'wb') as f:
        f.write(image_bytes)
    
    return str(filepath)


def save_container_file(openai_client, container_id, file_id, filename):
    """Download a container file (for example, chart PNG from code interpreter)."""
    output_dir = Path("agent_outputs")
    output_dir.mkdir(exist_ok=True)

    filepath = output_dir / filename
    file_content = openai_client.containers.files.content.retrieve(
        file_id=file_id,
        container_id=container_id
    )
    file_content.write_to_file(filepath)
    return str(filepath)


def main():
    # Initialize the project client
    project_endpoint = os.environ.get("PROJECT_ENDPOINT")
    agent_name = os.environ.get("AGENT_NAME", "main-agent")
    
    if not project_endpoint:
        print("Error: PROJECT_ENDPOINT environment variable not set")
        print("Please set it in your .env file or environment")
        return
    
    print("Connecting to Microsoft Foundry project...")
    credential = DefaultAzureCredential()
    project_client = AIProjectClient(
        credential=credential,
        endpoint=project_endpoint
    )
    
    # Get the OpenAI client for Responses API
    openai_client = project_client.get_openai_client()
    
    # Get the agent created in the portal
    print(f"Loading agent: {agent_name}")
    agent = project_client.agents.get(agent_name=agent_name)
    print(f"Connected to agent: {agent.name} (id: {agent.id})")
    
    # Create a conversation
    conversation = openai_client.conversations.create(items=[])
    print(f"Conversation created (id: {conversation.id})")
    
    # Chat loop
    print("\n" + "="*60)
    print("IT Support Agent Ready!")
    print("Ask questions, request data analysis, or get help.")
    print("Type 'exit' to quit.")
    print("="*60 + "\n")
    
    while True:
        user_input = input("You: ").strip()
        
        if user_input.lower() in ['exit', 'quit', 'bye']:
            print("Goodbye!")
            break
        
        if not user_input:
            continue
        
        # Add user message to conversation
        openai_client.conversations.items.create(
            conversation_id=conversation.id,
            items=[{"type": "message", "role": "user", "content": user_input}]
        )
        
        # Get response from agent
        print("\n[Agent is thinking...]")
        response = openai_client.responses.create(
            conversation=conversation.id,
            extra_body={"agent_reference": {"name": agent.name, "type": "agent_reference"}},
            input=""
        )

        if hasattr(response, 'output_text') and response.output_text:
            print(f"\nAgent: {response.output_text}\n")

        # Always inspect structured output too (code interpreter charts usually arrive here)
        if hasattr(response, 'output') and response.output:
            image_count = 0
            for item in response.output:
                if not hasattr(item, 'type'):
                    continue

                if item.type == 'message' and hasattr(item, 'content'):
                    for content in item.content:
                        if hasattr(content, 'annotations') and content.annotations:
                            for annotation in content.annotations:
                                if getattr(annotation, 'type', None) == 'container_file_citation':
                                    image_count += 1
                                    filename = getattr(annotation, 'filename', None) or f"chart_{image_count}.png"
                                    filepath = save_container_file(
                                        openai_client=openai_client,
                                        container_id=annotation.container_id,
                                        file_id=annotation.file_id,
                                        filename=filename
                                    )
                                    print(f"[Agent generated a chart - saved to: {filepath}]")

                elif item.type == 'image':
                    image_count += 1
                    filename = f"chart_{image_count}.png"

                    # Handle direct base64 image payloads
                    if hasattr(item, 'image') and hasattr(item.image, 'data'):
                        filepath = save_image(item.image.data, filename)
                        print(f"\n[Agent generated an image - saved to: {filepath}]")
                    else:
                        print(f"\n[Agent generated an image]")
                elif item.type == 'file':
                    print(f"\n[Agent created a file]")


if __name__ == "__main__":
    main()
