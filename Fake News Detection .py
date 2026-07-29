#!/usr/bin/env python
# coding: utf-8

# In[4]:


import numpy as np
import pandas as pd
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# In[17]:


news_df = pd.read_csv('fake_news_dataset_20000.csv')


# In[18]:


news_df.head()


# In[19]:


news_df.shape


# In[20]:


news_df.isna().sum()


# In[21]:


news_df = news_df.fillna(' ')


# In[22]:


news_df.isna().sum()


# In[23]:


news_df['content'] = news_df['author']+" "+news_df['title']


# In[24]:


news_df


# In[25]:


news_df['content']


# In[26]:


news_df['content'][19997]


# In[27]:


ps = PorterStemmer()
def stemming(content):
    stemmed_content = re.sub('[^a-zA-Z]',' ',content)
    stemmed_content = stemmed_content.lower()
    stemmed_content = stemmed_content.split()
    stemmed_content = [ps.stem(word) for word in stemmed_content if not word in stopwords.words('english')]
    stemmed_content = ' '.join(stemmed_content)
    return stemmed_content


# In[28]:


news_df['content'] = news_df['content'].apply(stemming)


# In[30]:


news_df['content']


# In[31]:


X = news_df['content'].values
y = news_df['label'].values


# In[32]:


print(X)


# In[5]:


vectorization = TfidfVectorizer()
X_train = vectorization.fit_transform()
X_test = vectorization.transform()


# In[ ]:


print(X)


# In[ ]:


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,stratify=y, random_state=1)


# In[6]:


X_train.shape

X_test.shape
# In[7]:


model = LogisticRegression()
model.fit(X_train,y_train)


# In[61]:


train_y_pred = model.predict(X_train)
print("train accurracy :",accuracy_score(train_y_pred,y_train))


# In[62]:


test_y_pred = model.predict(X_test)
print("train accurracy :",accuracy_score(test_y_pred,y_test))


# In[75]:


input_data = X_test[1]
prediction = model.predict(input_data)
if prediction[0] == 1:
    print('Fake news')
else:
    print('Real news')


# In[64]:


news_df['content']


# In[ ]:




