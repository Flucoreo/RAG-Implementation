"""
Basic conversations with local LLM, without LangChain
"""

from openai import OpenAI


client = OpenAI(
    base_url="http://localhost:1234/v1",
    api_key="dummy-key"
)


def get_chat_completion(prompt: str, model="google/gemma-3-12b"):
    """
    Chat with the LLM
    
    :param prompt: user's prompt
    :param model: the name of the model to use
    """

    user_message = {"role": "user", "content": prompt}

    # Calling the ChatCompletion API
    res = client.chat.completions.create(
       model=model,
       messages=[user_message],
    )

    # Returning the extracted response
    return res.choices[0].message.content


if __name__ == "__main__":
    response = get_chat_completion("What is the tallest building in the world?!")
    print(response)
