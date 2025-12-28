import pandas as pd


def format_test_questions():
    data = pd.read_csv("../test_questions.csv")
    data = data.drop(data.columns[0], axis=1)
    data = data.drop(["persona_name", "query_style", "query_length", "synthesizer_name"], axis=1)

    print(data.head())

def main():
    format_test_questions()

if __name__ == "__main__":
    main()
