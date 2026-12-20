use std::collections::HashMap;

use async_openai::{
    config::OpenAIConfig,
    types::chat::{
        ChatCompletionToolChoiceOption, CreateChatCompletionRequestArgs,
        CreateChatCompletionResponse, ToolChoiceOptions,
    },
};
use serde_json::Value;

use crate::{agent::event::ContentItem, agent::model::Agent, llm::llm_request::LlmRequest};

pub struct ThinkResponse {
    pub response: CreateChatCompletionResponse,
    pub tool_call_extras: HashMap<String, Value>,
}

impl Agent {
    pub async fn think(
        &self,
        client: &async_openai::Client<OpenAIConfig>,
        llm_request: LlmRequest,
    ) -> anyhow::Result<ThinkResponse> {
        let messages = llm_request.build_message()?;
        let tools = self.tool_definitions();

        let mut builder = CreateChatCompletionRequestArgs::default();
        builder
            .model(&self.model)
            .max_tokens(8192u32)
            .messages(messages);

        if !tools.is_empty() {
            let tool_choice = match llm_request.tool_choice {
                crate::llm::llm_request::ToolChoice::Auto => {
                    ChatCompletionToolChoiceOption::Mode(ToolChoiceOptions::Auto)
                }
                crate::llm::llm_request::ToolChoice::Required => {
                    ChatCompletionToolChoiceOption::Mode(ToolChoiceOptions::Required)
                }
            };
            builder.tools(tools).tool_choice(tool_choice);
        }

        let request = builder.build()?;

        let extra_by_id: HashMap<&str, &Value> = llm_request
            .contents
            .iter()
            .filter_map(|item| match item {
                ContentItem::ToolCall(tc) => tc
                    .extra_content
                    .as_ref()
                    .map(|extra| (tc.tool_call_id.as_str(), extra)),
                _ => None,
            })
            .collect();

        let mut request_json = serde_json::to_value(&request)?;
        inject_tool_call_extras(&mut request_json, &extra_by_id);

        let raw_response: Value =
            crate::llm::client::retry_llm(|| async {
                client.chat().create_byot(request_json.clone()).await
            })
            .await?;
        let tool_call_extras = extract_tool_call_extras(&raw_response);
        let response: CreateChatCompletionResponse = serde_json::from_value(raw_response)?;

        Ok(ThinkResponse {
            response,
            tool_call_extras,
        })
    }
}

fn inject_tool_call_extras(request_json: &mut Value, extra_by_id: &HashMap<&str, &Value>) {
    if extra_by_id.is_empty() {
        return;
    }
    let Some(messages) = request_json.get_mut("messages").and_then(Value::as_array_mut) else {
        return;
    };
    for message in messages {
        let Some(tool_calls) = message.get_mut("tool_calls").and_then(Value::as_array_mut) else {
            continue;
        };
        for tool_call in tool_calls {
            let Some(obj) = tool_call.as_object_mut() else {
                continue;
            };
            if let Some(id) = obj.get("id").and_then(Value::as_str)
                && let Some(extra) = extra_by_id.get(id)
            {
                obj.insert("extra_content".to_owned(), (*extra).clone());
            }
        }
    }
}

fn extract_tool_call_extras(raw_response: &Value) -> HashMap<String, Value> {
    let mut extras = HashMap::new();
    let Some(tool_calls) = raw_response
        .pointer("/choices/0/message/tool_calls")
        .and_then(Value::as_array)
    else {
        return extras;
    };
    for tool_call in tool_calls {
        let Some(id) = tool_call.get("id").and_then(Value::as_str) else {
            continue;
        };
        if let Some(extra) = tool_call.get("extra_content") {
            extras.insert(id.to_owned(), extra.clone());
        }
    }
    extras
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn extract_tool_call_extras_captures_extra_content_by_id() {
        let raw_response = json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": { "name": "search", "arguments": "{}" },
                            "extra_content": {
                                "google": { "thought_signature": "sig_abc" }
                            }
                        },
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": { "name": "calc", "arguments": "{}" }
                        }
                    ]
                }
            }]
        });

        let extras = extract_tool_call_extras(&raw_response);
        assert_eq!(extras.len(), 1);
        assert_eq!(
            extras.get("call_1"),
            Some(&json!({ "google": { "thought_signature": "sig_abc" } }))
        );
        assert!(!extras.contains_key("call_2"));
    }

    #[test]
    fn inject_tool_call_extras_attaches_matching_extra_content() {
        let mut request_json = json!({
            "model": "gemini-3.8-flash",
            "messages": [
                { "role": "user", "content": "hi" },
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": { "name": "search", "arguments": "{}" }
                        },
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": { "name": "calc", "arguments": "{}" }
                        }
                    ]
                }
            ]
        });

        let extra = json!({ "google": { "thought_signature": "sig_xyz" } });
        let mut extra_by_id = HashMap::new();
        extra_by_id.insert("call_1", &extra);

        inject_tool_call_extras(&mut request_json, &extra_by_id);

        assert_eq!(
            request_json.pointer("/messages/1/tool_calls/0/extra_content"),
            Some(&extra)
        );
        assert!(
            request_json
                .pointer("/messages/1/tool_calls/1/extra_content")
                .is_none()
        );
    }
}
