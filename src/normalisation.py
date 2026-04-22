# Normalisation of the Description fields from AG News dataset
import re
import pandas as pd
import unicodedata

STOPWORDS = {
    "the","and","is","in","it","of","to","a","for","on","with","as","at","by",
    "an","be","this","that","from","or","are","was","were","has","have","had",
    "but","not","they","their","its","if","we","you","he","she","them","his","her",
    "our","us","will","would","can","could","should","about","into","over","after",
    "before","between","out","up","down","so","than","too","very"
}

#---------- Utility Functions ------------
def replace_numbers(text):
    text = re.sub(r"\d+", "<NUM>", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def remove_diacritics(text):
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return text

def remove_stopwords(text):
    return [w for w in text if w not in STOPWORDS]

def clean_ws(text):
    text = re.sub(r"\s+", " ", str(text)).strip()
    return text

def tokenise_str(text):
    return text.split()

def remove_punctuation(text):
    text = re.sub(r"[-–—−]", " ", text) # removes some special dashes I was still seeing
    text = re.sub(r"[^\w\s]", " ", text)   #removes rest
    text = re.sub(r"\s+", " ", text).strip()
    return text


#-----------Normalisation functions ------------------

def import_data(filepath):
    """
    Imports the data from it's location on disk as a pandas DataFrame
    Args:
        filepath (str): path to the csv file
    Returns:
        df (pd.DataFrame): Pandas dataframe with 3 columns
    """
    df = pd.read_csv(filepath, header=None, names=["class", "title", "description"])
    return df

def normalise_lower_case(df):
    """
    Lower cases all the rows for title and descriptions
    Args:
        df (pd.DataFrame): pandas df
    Returns:
        df (pd.DataFrame): Normalised dataframe
    """
    df = df.copy()
    df["title"] = df["title"].str.lower()
    df["description"] = df["description"].str.lower()

    return df

def normalise_punctuation(df):
    """
    Removes the unnecesary puntuation, replaces it with a space
    """
    df = df.copy()
    df["title"] = df["title"].astype(str).apply(remove_punctuation)
    df["description"] = df["description"].astype(str).apply(remove_punctuation)

    return df

def normalise_diacritics(df):
    df = df.copy()

    df["title"] = df["title"].astype(str).apply(remove_diacritics)

    df["description"] = df["description"].astype(str).apply(remove_diacritics)

    return df

def normalised_numbers(df):
    df = df.copy()

    df["title"] = df["title"].astype(str).apply(replace_numbers)

    df["description"] = df["description"].astype(str).apply(replace_numbers)

    return df

def normalise_whitespace(df):
    df = df.copy()

    df["title"] = df["title"].apply(clean_ws)
    df["description"] = df["description"].apply(clean_ws)
    return df

def normalise_stopwords(df):
    df = df.copy()
    df["title"] = df["title"].apply(remove_stopwords)
    df["description"] = df["description"].apply(remove_stopwords)
    return df

def tokenise_column(text):
    return text.split()

def normalise_tokenise(df):
    df = df.copy()
    df["title"] = df["title"].apply(tokenise_column)
    df["description"] = df["description"].apply(tokenise_column)
    return df

def get_tokens(df):
    """
    Returns tokenised descriptions
    """
    return df["description"].tolist()

def normalise_text(df):
    df = normalise_lower_case(df)
    df = normalise_diacritics(df)
    df = normalise_punctuation(df)
    df = normalised_numbers(df)
    df = normalise_whitespace(df)
    df = normalise_tokenise(df)
    df = normalise_stopwords(df)
    return df

    


if __name__ == "__main__":
    pass