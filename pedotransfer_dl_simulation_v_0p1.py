import pandas as pd
import numpy as np
import os
import pylab as pl

import itertools
from scipy import stats
import tensorflow as tf
from tensorflow.keras.utils import to_categorical, plot_model
from keras.layers import Dense, Dropout, Normalization, SimpleRNN
from sklearn.impute import KNNImputer
from sklearn.model_selection import train_test_split  
from sklearn.metrics import plot_confusion_matrix, confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import classification_report, r2_score, mean_squared_error
from keras.models import Sequential
from keras.constraints import NonNeg
    
from keras.layers import Input, Concatenate
from keras.models import Model
 
    
def create_model(x, shape):
    act={0:'linear', 1:'relu', 2:'tanh', 3:'sigmoid', 4:'swish'}
    af=act[int(x[3])]
    model = Sequential()
    #Normalization()
    model.add(Dense(x[1], input_dim=shape[0], activation=af, name='layer_0'))    
    model.add(Dropout(x[2], name='dropout_0'))
    for i in range(1,x[0]):
        #Normalization()
        model.add(Dense(x[1], activation=af, name='layer_'+str(i)))
        model.add(Dropout(x[2], name='dropout_'+str(i)))
        #Normalization()
        
    oaf=act[int(x[4])]
        
    model.add(Dense(shape[1], activation=oaf, name='output'))
    model.compile(loss='mse', optimizer='adam', metrics=['mae'])
    return model


#%%
from read_data_pedotransfer import *
from read_data_z3 import *
from read_data_klotar import *
from read_data_mehdi import *

pd.options.display.float_format = '{:.3f}'.format

for run in range(0, 100):
    random_seed=run*37+111
    datasets = [
        read_pedotransfer(dataset='Amazon', seed=random_seed, plot=False),
        read_pedotransfer(dataset='Brazil' , seed=random_seed, plot=False),
        read_pedotransfer(dataset='Denmark', seed=random_seed, plot=False), # https://acsess.onlinelibrary.wiley.com/doi/10.2136/vzj2019.06.0063
        #read_zhang(target='UCS', dataset='Z3', seed=random_seed),
        #read_klotar(dataset='K$_{10}$', test=-1, seed=random_seed, plot=False),
        #read_klotar(dataset= 'K$_{S}$', test=-1, seed=random_seed, plot=False),
        #read_mehdi(dataset='K$sat$', test=-1, seed=random_seed, plot=False),            
        ]
    
    
    for dataset in datasets:#[:1]:
        dr=dataset['name'].replace(' ','_').replace("'","").lower()
        path='./json_pedotransfer_function_'+dr+'/'
        path=path.replace('$','').replace('{','').replace('}','')

        os.system('mkdir -p '+path)
        
        dataset_name                    = dataset['name']
        y_train, y_test                 = dataset['y_train'].T, dataset['y_test'].T
        X_train, X_test                 = dataset['X_train'], dataset['X_test']
        target_names                    = dataset['target_names']
         
        n_samples, n_features  = X_train.shape
       
        # model parametrization        
        M={
           'M1' :[ 1,     100,    0.05,    1, 1], 
           'M2' :[ 2,     100,    0.05,    1, 1], 
           'M3' :[ 3,     100,    0.05,    1, 1], 
           'M4' :[ 4,     100,    0.05,    1, 1],
           'M5' :[ 5,     100,    0.05,    1, 1],
           'M6' :[ 6,     100,    0.05,    1, 1], 
           'M7' :[ 7,     100,    0.05,    1, 1], 
           'M8' :[ 8,     100,    0.05,    1, 1], 
           'M9' :[ 9,     100,    0.05,    1, 1], 
           'M12':[12,     100,    0.05,    1, 1], 
           #'LM':[ 1,       1,    0.05,    0, 0], 
          }
        
        n_outputs=y_train.shape[1]
        
        for model_name in M:
            x=M[model_name]
                
            model=create_model(x, (X_train.shape[1], n_outputs) )
            model.summary()
            plot_model(model, show_shapes=True, show_dtype=True, show_layer_activations=True,)
            
            callback = tf.keras.callbacks.EarlyStopping(monitor='loss', patience=10000)
            history = model.fit(X_train,y_train, epochs=5000, 
                                batch_size=int(n_samples/1), 
                                callbacks=[callback],
                                verbose=0,)
    
            y_pred=model.predict(X_test)
            #pl.plot(history.history['loss'])
            pl.show()
            targets = [i.replace('T','$\\theta_{')+'}$' for i in target_names]
            targets = target_names
            l=[]
            #%%
            npl=int((y_test.shape[1]+1)/2 if y_test.shape[1]%2 else y_test.shape[1]/2)
            fig, ax = pl.subplots(2, npl, constrained_layout=True)
            l=[]
            for i in range(y_test.shape[1]):               
                r2=r2_score(y_test[:,i], y_pred[:,i])
                r=stats.pearsonr(y_test[:,i], y_pred[:,i])[0]
                rmse=mean_squared_error(y_test[:,i], y_pred[:,i])**0.5
                #pl.figure()
                
                #ax.flat[i].plot(y_test[:,i], y_test[:,i], y_pred[:,i], y_test[:,i], '.')
                ax.flat[i].set_title('('+model_name+') '+dataset_name+' - '+targets[i]+'\n'+"R=%0.3f"%(r))            
                ax.flat[i].set_aspect('equal')

                #ax.flat[i].plot(y_train[:,i].ravel(),     y_train[:,i].ravel(), 'k-', label=None, alpha=0.8,)
                #ax.flat[i].plot(y_train[:,i].ravel(), 1.2*y_train[:,i].ravel(), 'y-', label=None, alpha=0.8,)
                #ax.flat[i].plot(y_train[:,i].ravel(), 0.8*y_train[:,i].ravel(), 'c-', label=None, alpha=0.8,)
               
                ax.flat[i].plot(y_test[:,i].ravel(),    y_test[:,i].ravel(), 'k-', label=None, alpha=0.8,)
                ax.flat[i].plot(y_test[:,i].ravel(), 1.1*y_test[:,i].ravel(), 'y-', label='10\% inc.', alpha=0.8,)
                ax.flat[i].plot(y_test[:,i].ravel(), 0.9*y_test[:,i].ravel(), 'c-', label='10\% dec.', alpha=0.8,)
               
                ##ax.flat[i].plot(y_train.ravel(), y_train.ravel(), 'k-', label=None, alpha=0.8,)
                ##ax.flat[i].plot(y_train.ravel(), y_train_pred.ravel(), 'b.',label='Train', alpha=0.79,)
                if y_test.shape[0] > 0:
                    #ax.flat[i].plot(y_test[:,i].ravel(), y_test[:,i].ravel(), y_test[:,i].ravel(), y_pred[:,i].ravel(), '.')
                    ax.flat[i].plot(y_test[:,i].ravel(), y_test[:,i].ravel(),  'k-', label=None, alpha=0.8,)
                    ax.flat[i].plot(y_test[:,i].ravel(), y_pred[:,i].ravel(), 'r.' ,label='Test', alpha=0.79,)
                ##ax.flat[i].ylabel(dataset_name)
                #ax.flat[i].set_aspect('equal')
                #if i==(y_test.shape[1]-1):
                #     ax.flat[i].legend(bbox_to_anchor=(2.5,0.5))
                #     #fig.legend(loc='upper right')
                #pl.legend([line1, line2, line3], ['label1', 'label2', 'label3'])

                dic={'Run':run,'Model':model_name, 'Dataset':dataset_name, 
                     'Target':targets[i],
                     'y_test':y_test[:,i], 'y_pred': y_pred[:,i], 
                     'No. layers':x[0], 'Hidden Act.function':x[3],
                     'Output Act.function':x[4], 'Dropout rate': x[2], 
                     'R$^2$':r2, 'R':r, 'RMSE':rmse, }
                l.append(dic)
                print(dic.values())
            pl.show()
            #%%
            dat=pd.DataFrame(l)
            js=path+dataset_name+'model_'+model_name+'_'+str(run)+'.json'
            js=js.replace('$','').replace('{','').replace('}','')
            dat.to_json(js)
