def build_mcp_tool_descriptor(name: str, description: str, properties: dict, required: list[str]) -> dict:
    """
    Returns a dictionary with name, description and inputSchema.
    """
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        },
    }