import json
from collections import Counter

with open('') as f:
    data = [json.loads(line) for line in f]
    
counter = Counter()
for item in data:
    counter.update((str(item['output']),))

# percentage of each score
total = sum(counter.values())
for score in sorted(counter):
    print(f'Score {score}: {counter[score]} ({counter[score] / total:.2%})')
    