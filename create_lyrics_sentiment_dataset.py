import pandas as pd

# Load the main spreadsheet
df = pd.read_excel('dylan_scott.xlsx')

# Create a new DataFrame with just the lyric and sentiment columns
# Use 'notes' as the lyric and 'classifier_label' as the sentiment
new_df = df[['notes', 'classifier_label']].copy()
new_df = new_df.rename(columns={'notes': 'lyric', 'classifier_label': 'sentiment'})

# Drop rows with missing values in either column
new_df = new_df.dropna(subset=['lyric', 'sentiment'])

# Save to a new Excel file
new_df.to_excel('lyrics_sentiment_dataset.xlsx', index=False)
print('Created lyrics_sentiment_dataset.xlsx with lyric and sentiment columns.')
