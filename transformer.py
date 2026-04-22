### Transformer -> pipeline: sentemnent analysis 


#from transformers import pipeline
#classifier = pipeline("sentiment-analysis")
#sentence = "I love you, but I don't like your attitude."
#result = classifier(sentence)
#print('Sentence:',sentence)
#print('Output:',result)




### Transformer -> pipeline: text generation analysis 


#from transformers import pipeline
#generator = pipeline("text-generation", model = "distilgpt2")
#in_sen = "I eat"
#res = generator(in_sen, max_length = 30, num_return_sequences = 2)
#print('Incomplete Sentence:',in_sen)
#print('After generation:',res)





### Transformer -> zero shot classification to find out the sentence label

#from transformers import pipeline
#classifier = pipeline("zero-shot-classification")
#given_sentence = "This is a course about Python List comprehension."
#res = classifier(given_sentence, candidate_labels = ["education", "politics", "business", "science", "math"])
#print('Given Sentence:', given_sentence)
#print('By using classifier:',res)


### tokenizer for sequence classification task

from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
model_name = "distilbert-base-uncased-finetuned-sst-2-english" 
model = AutoModelForSequenceClassification.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

print("Model:", model)
print("Tokenizer", tokenizer)
classifier = pipeline("sentiment-analysis", model = model, tokenizer = tokenizer)
print("Classifier:", classifier)
sentence = "I love you."
res = classifier(sentence)
print('Given Sentence:', sentence)
print('Output:',res)

