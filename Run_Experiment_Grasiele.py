# -*- coding: utf-8 -*

import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import numpy as np
from keras.models import Sequential
from keras.layers import Dense, Dropout
import tensorflow as tf
from tensorflow.keras.utils import plot_model
import os
import pylab as pl
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.metrics import classification_report, r2_score, mean_squared_error

path_results = './Results_Experiments/'

show_plots = True

data_data_sets = [
    (
        './data/data_pedotransfer/datacovariate.xlsx',
        'Brazil',
        ['Clay', 'Sand', 'BD', 'PR', 'GMD', 'MWD', 'OM', 'CEC', 'T0'],
        [],
    ),
    (
        './data/data_pedotransfer/datacovariate.xlsx',
        'Denmark',
        ['Clay', 'Sand', 'BD', 'PR', 'GMD', 'MWD', 'OM', 'CEC', 'T0'],
        [],
    ),
    (
        './data/data_pedotransfer/data.xlsx',
        'Amazon',
        ['OM', 'S', 'Si', 'Cl', 'BD'],
        [],
    ),
]
drop_nan = True
test_rate = 0.3

min_run = 0
max_run = 100
operands_seed = [37, 111]

monitor_early_stop = 'loss'
patience_early_stop = 10000
epochs = 5000

models = {}
for i in range(1, 13):
    models['M' + str(i)] = [i, 100, 0.05, 1, 1]

def read_data(data_file=None, data_set=None, drop_nan=True, input_vars=None, categorical_vars=None, test_rate=0.3, random_seed=None):
    data_table = pd.read_excel(data_file, sheetname=data_set)
    if drop_nan:
        data_table.dropna(inplace=True)

    output_vars = data_table.columns.drop(input_vars)

    X = data_table[input_vars]
    Y = data_table[output_vars]

    if (not (categorical_vars is None)) and (len(categorical_vars) > 0):
        for cat_var in categorical_vars:
            le = LabelEncoder()
            le.fit(X[cat_var].values.ravel())
            X[cat_var] = le.transform(X[cat_var].values.ravel()).reshape(-1, 1)

    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=test_rate, random_state=random_seed)

    n_samples, n_features = X_train.shape

    regression_data = {
        'name'      : data_set,
        'features'  : np.array(input_vars),
        'targets'   : output_vars,
        'n_samples' : n_samples,
        'n_features': n_features,
        'X_train'   : X_train.values,
        'Y_train'   : Y_train.values,
        'X_test'    : X_test.values,
        'Y_test'    : Y_test.values,
        'reference' : "https://doi.org/10.2136/vzj2019.06.0063; https://data.mendeley.com/datasets/c6zgvgtkyc/1",
    }

    return regression_data

def create_model(model_params=None, input_vars=None, output_vars=None):
    code_act_func = {
        0: 'linear',
        1: 'relu',
        2: 'tanh',
        3: 'sigmoid',
        4: 'swish',
    }

    act_func = code_act_func[model_params[3]]

    model = Sequential()
    model.add(Dense(model_params[1], input_dim=len(input_vars), activation=act_func, name='layer_0'))
    model.add(Dropout(model_params[2], name='dropout_0'))
    for i in range(1, model_params[0]):
        model.add(Dense(model_params[1], activation=act_func, name='layer_' + str(i)))
        model.add(Dropout(model_params[2], name='dropout_' + str(i)))

    output_act_func = code_act_func[model_params[4]]

    model.add(Dense(len(output_vars), activation=output_act_func, name='output'))
    model.compile(loss='mse', optimizer='adam', metrics=['mae'])

    return model

def experiment(path_results=None, show_plots=True):
    for run in range(min_run, max_run):
        random_seed = run * operands_seed[0] + operands_seed[1]

        data_sets = []
        for data_file, data_set, input_vars, categorical_vars in data_data_sets:
            aux = read_data(data_file=data_file, data_set=data_set, drop_nan=drop_nan, input_vars=input_vars, categorical_vars=categorical_vars, test_rate=test_rate, random_seed=random_seed)
            data_sets.append(aux)

        for data_set in data_sets:
            path_json = data_set['name'].replace(' ', '_').replace("'", "").lower()
            path_json = path_results + 'json_' + path_json + '/'
            os.system('mkdir  ' + path_json)

            for model_name in models:
                model_params = models[model_name]

                model = create_model(model_params=model_params, input_vars=data_set['features'], output_vars=data_set['targets'])
                model.summary()

                plot_model(model, show_shapes=True, show_dtype=True, show_layer_activations=True)

                callback = tf.keras.callbacks.EarlyStopping(monitor=monitor_early_stop, patience=patience_early_stop)
                model_adjust = model.fit(data_set['X_train'], data_set['Y_train'], epochs=epochs, batch_size=data_set['n_samples'], callbacks=[callback], verbose=0)

                y_pred = model.predict(data_set['X_test'])

                if show_plots:
                    pl.show()

                num_plots = int((y_pred.shape[1] + 1) / 2 if data_set['Y_test'].shape[1] % 2 else data_set['Y_test'].shape[1] / 2)
                fig, ax = pl.subplots(2, num_plots, constrained_layout=True)

                new_output_vars = [i.replace('T', '$\\theta_{') + '}$' for i in data_set['targets']]
                results = []
                for i in range(data_set['Y_test'].shape[1]):
                    r2 = r2_score(data_set['Y_test'][:, i], y_pred[:, i])
                    rmse = mean_squared_error(data_set['Y_test'][:, i], y_pred[:, i]) ** 0.5

                    ax.flat[i].plot(data_set['Y_test'][:, i], data_set['Y_test'][:, i], y_pred[:, i], data_set['Y_test'][:, i], '.')
                    ax.flat[i].set_title('(' + model_name + ') ' + data_set['name'] + ' - ' + new_output_vars[i] + '\n' + "R$^2$=%0.3f" % (r2))
                    ax.flat[i].set_aspect('equal')
                    result = {
                        'Run'                 : run + 1,
                        'Model'               : model_name,
                        'Dataset'             : data_set['name'],
                        'Target'              : new_output_vars[i],
                        'Y_test'              : data_set['Y_test'][:, i],
                        'y_pred'              : y_pred[:, i],
                        'Num. Layers'         : model_params[0],
                        'Hidden Act. Function': model_params[3],
                        'Output Act. Function': model_params[4],
                        'Dropout rate'        : model_params[2],
                        'R$^2$'               : r2,
                        'RMSE'                : rmse,
                    }
                    results.append(result)
                if show_plots:
                    pl.show()

                data_table = pd.DataFrame(results)
                data_table.to_json(path_json + data_set['name'] + '_model_' + model_name + '_' + str(run + 1) + '.json')

data_sets = []
for data_file, data_set, input_vars, categorical_vars in data_data_sets:
    aux = read_data(data_file=data_file, data_set=data_set, drop_nan=drop_nan, input_vars=input_vars, categorical_vars=categorical_vars, test_rate=test_rate, random_seed=1)
    data_sets.append(aux)

print(data_sets)