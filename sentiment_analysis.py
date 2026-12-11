import dotenv
import os
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from transformers import pipeline

dotenv.load_dotenv()


class Analyzer:
    def __init__(self):
        self.classifier = pipeline(
            "zero-shot-classification", model="typeform/distilbert-base-uncased-mnli"
        )

        self.messages: list[ChatCompletionMessageParam] = [
            {
                "role": "system",
                "content": """Classify the sentiment of the text as positive,negative, or neutral""",
            },
            {
                "role": "user",
                "content": """I absolutely love this resturant! The food is amazing and the service is top-notch.""",
            },
            {
                "role": "assistant",
                "content": """sentiment: positive""",
            },
            {
                "role": "user",
                "content": """I absolutely hate this resturant! The food is terrible and the service is awful.""",
            },
            {
                "role": "assistant",
                "content": """sentiment: negative""",
            },
            {
                "role": "user",
                "content": """it was an average experience. The food was okay, and the service was decent.""",
            },
            {
                "role": "assistant",
                "content": """sentiment: neutral""",
            },
        ]

    def sentiment_analysis(self, text):
        labels = ["positive", "negative", "neutral"]

        result = self.classifier(text, candidate_labels=labels)

        return result


def main():
    analyzer = Analyzer()
    sentiment = analyzer.sentiment_analysis("the movie is perfect")
    print(sentiment)


if __name__ == "__main__":
    main()
