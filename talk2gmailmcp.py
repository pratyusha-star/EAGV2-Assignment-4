import os
import asyncio
import shlex
from dotenv import load_dotenv
from google import genai
from concurrent.futures import TimeoutError

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


# Load environment variables from .env file
load_dotenv()

# Access your API key and initialize Gemini client
api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)

max_iterations = 3
last_response = None
iteration = 0
iteration_response = []


async def generate_with_timeout(client, prompt, timeout=30):
    try:
        loop = asyncio.get_event_loop()
        response = await asyncio.wait_for(
            loop.run_in_executor(
                None,
                lambda: client.models.generate_content(
                    model="gemini-2.0-flash",
                    contents=prompt
                )
            ),
            timeout=timeout
        )
        return response
    except TimeoutError:
        raise


def reset_state():
    global last_response, iteration, iteration_response
    last_response = None
    iteration = 0
    iteration_response = []


async def main():
    reset_state()

    # Resolve Gmail MCP server command and args
    server_cmd = os.getenv("GMAIL_MCP_CMD", "python3")
    server_args_env = os.getenv(
        "GMAIL_MCP_ARGS",
        "/Users/pratyushad/Documents/APP/gmail_mcp_server.py"
    )
    server_args = shlex.split(server_args_env) if server_args_env else []

    server_params = StdioServerParameters(
        command=server_cmd,
        args=server_args
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools_result = await session.list_tools()
            tools = tools_result.tools

            tools_description_lines = []
            for i, tool in enumerate(tools):
                try:
                    params = getattr(tool, 'inputSchema', {}) or {}
                    desc = getattr(tool, 'description', 'No description available')
                    name = getattr(tool, 'name', f'tool_{i}')

                    if 'properties' in params:
                        param_details = []
                        for param_name, param_info in params['properties'].items():
                            param_type = param_info.get('type', 'unknown')
                            has_default = 'default' in param_info
                            default_str = f" (default={param_info['default']})" if has_default else ""
                            param_details.append(f"{param_name}: {param_type}{default_str}")
                        params_str = ', '.join(param_details)
                    else:
                        params_str = 'no parameters'

                    tools_description_lines.append(f"- {name}({params_str}) - {desc}")
                except Exception:
                    tools_description_lines.append(f"- tool_{i} - Error reading tool metadata")

            tools_description = "\n".join(tools_description_lines)

            system_prompt = f"""You are an automation agent that must send a test email using the available Gmail tools.

Available tools (names and parameters):
{tools_description}

You must respond with EXACTLY ONE line in one of these formats (no extra text):
1) FUNCTION_CALL: function_name|param1|param2|...
2) FINAL_ANSWER: done

Rules:
- Choose the tool from the list that sends an email (e.g., send_email, gmail_send, send_message, etc.).
- Provide the required parameters in the order shown in the tool's parameters list.
- Use schema defaults for optional parameters not provided.
- After calling the send-email tool successfully, output FINAL_ANSWER: done.
- Do not repeat calls with the same parameters.

Examples (illustrative; use the actual tool name and parameter order from the tools above):
- FUNCTION_CALL: send_email|to@example.com|Test Subject|Hello body
- FINAL_ANSWER: done

DO NOT include any explanations or additional text. The response must be a single line."""

            # Concrete task
            recipient = "sn.pratyusha@gmail.com"
            subject = "Test Email from MCP Agent"
            body = "Hello from MCP Agent via Gmail MCP."
            query = f"Send an email to {recipient} with subject '{subject}' and body '{body}'."

            global iteration, last_response
            while iteration < max_iterations:
                if last_response is None:
                    current_query = query
                else:
                    current_query = current_query + "\n\n" + " ".join(iteration_response)
                    current_query = current_query + "  What should I do next?"

                prompt = f"{system_prompt}\n\nQuery: {current_query}"
                response = await generate_with_timeout(client, prompt)
                response_text = response.text.strip()

                # Find the first FUNCTION_CALL line if multiple
                for line in response_text.split('\n'):
                    line = line.strip()
                    if line.startswith("FUNCTION_CALL:"):
                        response_text = line
                        break

                if response_text.startswith("FUNCTION_CALL:"):
                    _, function_info = response_text.split(":", 1)
                    parts = [p.strip() for p in function_info.split("|")]
                    func_name, params = parts[0], parts[1:]

                    # Find tool and schema
                    tool = next((t for t in tools if t.name == func_name), None)
                    if not tool:
                        iteration_response.append(f"Unknown tool: {func_name}")
                        break

                    schema = tool.inputSchema or {}
                    schema_properties = schema.get('properties', {})
                    required_props = set(schema.get('required', []) or [])

                    # Map positional params to schema properties with defaults
                    arguments = {}
                    for param_name, param_info in schema_properties.items():
                        param_type = param_info.get('type', 'string')
                        if params:
                            value = params.pop(0)
                        else:
                            if 'default' in param_info:
                                value = param_info['default']
                            elif param_name not in required_props:
                                # Skip optional without default
                                continue
                            else:
                                iteration_response.append(f"Missing required parameter: {param_name}")
                                value = None
                        if value is None:
                            continue

                        # Convert types
                        if param_type == 'integer':
                            arguments[param_name] = int(value)
                        elif param_type == 'number':
                            arguments[param_name] = float(value)
                        elif param_type == 'boolean':
                            if isinstance(value, bool):
                                arguments[param_name] = value
                            else:
                                arguments[param_name] = str(value).lower() in ("true", "1", "yes")
                        elif param_type == 'array':
                            if isinstance(value, str):
                                cleaned = value.strip('[]')
                                items = [v.strip() for v in cleaned.split(',') if v.strip()]
                            else:
                                items = list(value) if isinstance(value, (list, tuple)) else [value]
                            arguments[param_name] = items
                        else:
                            arguments[param_name] = str(value)

                    result = await session.call_tool(func_name, arguments=arguments)

                    # Collect result for iterative context
                    if hasattr(result, 'content'):
                        if isinstance(result.content, list):
                            iteration_result = [
                                item.text if hasattr(item, 'text') else str(item)
                                for item in result.content
                            ]
                        else:
                            iteration_result = str(result.content)
                    else:
                        iteration_result = str(result)

                    iteration_response.append(
                        f"Called {func_name} with {arguments}. Result: {iteration_result}."
                    )
                    last_response = iteration_result

                elif response_text.startswith("FINAL_ANSWER:"):
                    # Done
                    break

                iteration += 1


if __name__ == "__main__":
    asyncio.run(main())


