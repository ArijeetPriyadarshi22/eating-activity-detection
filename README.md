# Eating Detection acc-gyro

## Introduction

This project focuses on developing a machine learning-based approach for detecting eating activities using data from wearable devices. Specifically, we utilize accelerometer and gyroscope data to classify time periods as eating or non-eating.

The dataset employed for this study is the publicly available ["All-Day" dataset from Clemson University] (https://cecas.clemson.edu/~ahoover/allday/) , which contains labeled accelerometer and gyroscope data collected during various daily activities. Due to hardware constraints, I am using 42 days of data instead of 351 days. 

Mentioned approach leverages a hybrid deep learning model that combines Convolutional Neural Networks (CNNs) for feature extraction with Bidirectional Long Short-Term Memory (BiLSTM) layers for temporal pattern recognition. This model is trained and evaluated on the dataset to  detect eating activities.

Additionally, the project refers to the research paper ["Eating Detection Based on Wearable Sensors"] (https://www.mdpi.com/2306-5354/9/2/70). The effectiveness of our model is analyzed and compared against the methodology and results presented in the paper.

This repository contains the implementation details, data preprocessing steps and training model.

## Requirements

This project requires the following:
- Python 3.8.3
- TensorFlow 2.2.0
- NumPy 1.19.5
- Pandas 1.1.1
- tqdm 4.61.2


## Repository Structure

    model/                                      // code for data preprocessing and model training
        eating_detection_rnn_cnn.ipynb          // contains code for loading the data, labelling and preprocessing it and train the model

    data/                                       // contains file names and information about meals
        batch-unix.txt                          // filenames for all recordings in CAD dataset
        EVENTFiles                              // information for all meals in CAD dataset
        ShimmerData                             // contains accelerator and gyroscope data
        meals-shimmer.txt                       // information for all meals in CAD dataset

    images/                                     // contains flowchart 
        
## Flowchart

### Data loading and preprocessing

![Data loading and preprocessing](./images/load_all_data_flowchart.png)

### Training model 

![Training model](./images/train_rnn_model_detailed_flowchart.png)



