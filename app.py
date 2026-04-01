import streamlit as st
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import load_model
import pickle

st.title("Passenger survival chance in the titanic journey")

pclass = st.slider('Enter the passenger class for user', 1, 3)

sex = st.selectbox('Enter the passenger gender',['male','female'])

sibsp = st.slider('Enter the passenger sibling and spouse',1,8)


parch = st.slider('Enter the passenger parent and children',0,6)

fare = st.number_input('Enter the passenger fare')

Embarked = st.selectbox('Enter the passenger station from where they started the journey',['Cherbourg','Queenstown','Southampton'])

data = pd.DataFrame([{'Pclass':pclass, 'Sex':sex, 'SibSp':sibsp, 'Parch':parch, 'Fare':fare, 'Embarked':Embarked}])
if st.button('Data'):
    st.write(data)

    
model = load_model('titanic_model.h5')
with open('scaler.pkl','rb') as file:
    scaler = pickle.load(file)
    
with open('label_encoder.pkl','rb') as file:
    label = pickle.load(file)
    
with open('onehot_encoder.pkl','rb') as file:
    onehot = pickle.load(file)
    
data['Sex'] = label.transform(data['Sex'])
Embarked = onehot.transform(data[['Embarked']])

Embarked = pd.DataFrame(Embarked,columns = onehot.get_feature_names_out())

data = pd.concat([data.drop(columns = ['Embarked']), Embarked], axis=1)

data[['Pclass', 'SibSp', 'Parch', 'Fare']] = scaler.transform(data[['Pclass', 'SibSp', 'Parch', 'Fare']])

output = model.predict(data)

if st.button('Predict'):
    if output[0][0] > 0.5:
        st.write("The passenger is likely to survive with a probability of {:.2f}%".format(output[0][0]*100))
    else:
        st.write("The passenger is likely to not survive with a probability of {:.2f}%".format((output[0][0])*100))
print(output)
    

    

