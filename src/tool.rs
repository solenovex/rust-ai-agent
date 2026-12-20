use std::{collections::HashMap, sync::Arc};

use async_openai::types::chat::{ChatCompletionTool, ChatCompletionTools, FunctionObjectArgs};

use crate::{
    agent::context::ExecutionContext,
    tool::{
        calculator::CalculatorTool,
        file::{
            delete::DeleteFileTool, list::ListFileTool, read::ReadFileTool,
            read_media::ReadMediaTool, unzip::UnzipFileTool,
        },
        mcp::{client::McpClient, mcp_tool::McpTool},
        planning::CreateTasksTool,
        reflection::ReflectionTool,
        web_search::WebSearchTool,
    },
};

pub mod calculator;
pub mod file;
pub mod final_answer;
pub mod mcp;
pub mod memory_tool;
pub mod web_search;
pub mod planning;
pub mod reflection;
pub mod failing_tools;
pub mod code;

#[async_trait::async_trait]
pub trait Tool: Send + Sync {
    fn name(&self) -> &str;
    fn description(&self) -> &str;
    fn parameters(&self) -> serde_json::Value;
    async fn execute(&self, args_json: &str, context: &ExecutionContext) -> anyhow::Result<String>;
    fn requires_confirmation(&self) -> bool;

    fn confirmation_message_template(&self) -> &str {
        "The agent wants to execute '{name}' with arguments: {arguments}. Do you approve?"
    }

    fn get_confirmation_message(&self, arguments: &serde_json::Value) -> String {
        self.confirmation_message_template()
            .replace("{name}", self.name())
            .replace("{arguments}", &arguments.to_string())
    }

    fn definition(&self) -> anyhow::Result<ChatCompletionTools> {
        let mut parameters = self.parameters();
        crate::llm::client::sanitize_json_schema(&mut parameters);
        let function = FunctionObjectArgs::default()
            .name(self.name())
            .description(self.description())
            .parameters(parameters)
            .build()
            .map_err(|e| {
                anyhow::anyhow!("Failed to build tool definition for {}: {e}", self.name())
            })?;

        Ok(ChatCompletionTools::Function(ChatCompletionTool {
            function,
        }))
    }
}

pub type ToolBox = HashMap<String, Box<dyn Tool>>;

pub async fn build_toolbox() -> anyhow::Result<ToolBox> {
    let mut tools: Vec<Box<dyn Tool>> = vec![
        Box::new(CalculatorTool),
        Box::new(WebSearchTool),
        Box::new(UnzipFileTool),
        Box::new(ListFileTool),
        Box::new(DeleteFileTool),
        Box::new(ReadFileTool),
        Box::new(ReadMediaTool),
        Box::new(CreateTasksTool),
        Box::new(ReflectionTool),
    ];

    match McpClient::connect().await {
        Ok(mcp_client) => {
            let mcp_client = Arc::new(mcp_client);
            match mcp_client.list_tools().await {
                Ok(mcp_tools) => {
                    for tool in mcp_tools {
                        tools.push(Box::new(McpTool::new(mcp_client.clone(), tool)));
                    }
                }
                Err(err) => {
                    tracing::warn!("Failed to list MCP tools, continuing with built-in tools: {err}");
                }
            }
        }
        Err(err) => {
            tracing::warn!("MCP server connection failed, continuing with built-in tools: {err}");
        }
    }

    Ok(tools
        .into_iter()
        .map(|t| (t.name().to_owned(), t))
        .collect())
}
