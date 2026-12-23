import boto3
import json

prompt_data = """
Act as Shakespeare and write a poem about machine learning.
"""

bedrock = boto3.client(
    service_name="bedrock-runtime",
    region_name="ap-south-1"
)

model_id = "apac.amazon.nova-micro-v1:0"

payload = {
    "messages": [
        {
            "role": "user",
            "content": [
                {"text": prompt_data}
            ]
        }
    ],
    "inferenceConfig": {
        "maxTokens": 512,
        "temperature": 0.5,
        "topP": 0.9
    }
}

response = bedrock.invoke_model(
    body=json.dumps(payload),
    modelId=model_id,
    accept="application/json",
    contentType="application/json"
)

response_body = json.loads(response["body"].read())

response_text = response_body["output"]["message"]["content"][0]["text"]

print(response_text)