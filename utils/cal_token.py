import os
import json
import tiktoken
from tqdm import tqdm


encoding_name = 'o200k_base'
encoding = tiktoken.get_encoding(encoding_name)


def count_tokens(text: str) -> int:
    """Count the number of tokens in a given text using tiktoken."""
    tokens = encoding.encode(text)
    return len(tokens)

def count_file_tokens(file_path: str) -> int:
    """Count the number of tokens in a text file."""
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"The file {file_path} does not exist.")
    
    with open(file_path, 'r', encoding='utf-8') as file:
        len_list = []
        for line in tqdm(file.readlines(), desc="Counting tokens"):
            context = json.loads(line)['input']
            len_list.append(count_tokens(context))
    
    return len_list


# average, sum , max ,min , middle, 1/4, 3/4, 1/10, 9/10
def analyze_token_counts(token_counts: list) -> dict:
    """Analyze a list of token counts and return statistical measures."""
    if not token_counts:
        return {}
    
    sorted_counts = sorted(token_counts)
    total = sum(sorted_counts)
    count = len(sorted_counts)
    
    analysis = {
        'total_count': count,
        'average': total / count,
        'sum': total,
        'max': sorted_counts[-1],
        'min': sorted_counts[0],
        'middle': sorted_counts[count // 2],
        '1/4': sorted_counts[count // 4],
        '3/4': sorted_counts[(3 * count) // 4],     
        '1/10': sorted_counts[count // 10],
        '9/10': sorted_counts[(9 * count) // 10],
    }
    return analysis

if __name__ == "__main__":
    file_path = ""
    token_counts = count_file_tokens(file_path)
    analysis = analyze_token_counts(token_counts)
    for key, value in analysis.items():
        print(f"{key}: {value}")
