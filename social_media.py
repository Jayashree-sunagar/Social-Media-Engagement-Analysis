import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset and preprocess it
df = pd.read_csv('social_media_engagement1.csv')       
print(df.head())
print(df.info())
print(df.describe())
print(df.isnull().sum())


df['post_time'] = pd.to_datetime(df['post_time'], format='mixed',dayfirst=True) 

#creation of new column
df['total_engagement'] = df['likes'] + df['comments'] + df['shares']
print(df['total_engagement'])

# Exploratory Data Analysis (EDA)

#---1 .platform-wise Engagement
platform_engagement = df.groupby('platform')['total_engagement'].mean()
print(platform_engagement)

#---2.Content type performance:
content_performance = df.groupby('post_type')['total_engagement'].mean()
print(content_performance)

#---3.Engagement trend over time:
trend = df.groupby(df['post_time'].dt.to_period('M'))['total_engagement'].mean()
print(trend)

#---4.Top performing posts:
top_posts = df.sort_values(by='total_engagement', ascending=False).head(10)
print(top_posts)


#Visualization ::

platform_engagement.plot(kind='bar')
plt.title("platform-wise Engagement")
plt.xlabel("Platform")
plt.ylabel("Average Engagement")
plt.show()


trend.plot(kind='line')
plt.title("Engagement Trend Over Time")
plt.xlabel("Time")
plt.ylabel("Average Engagement")
plt.show()


sns.countplot(x='post_type', data=df)
plt.title("Content Type Distribution")      
plt.xlabel("Content Type")
plt.ylabel("Count")
plt.show()


sns.scatterplot(x="sentiment_score", y="total_engagement", data=df)
plt.title("Sentiment Score vs Engagement")
plt.xlabel("Sentiment Score")
plt.ylabel("Total Engagement")
plt.show()
