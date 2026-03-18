# Voting SVC, LinearSVC, XGB, LGBM, RandomForest, LogisticRegression - 2023년 5월 14일 제출 (캐글 Public 정확도 74.217%)

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression

train_data = pd.read_csv('/kaggle/input/skku-2023-1-machine-learning-second-project/train.csv')
test_data = pd.read_csv('/kaggle/input/skku-2023-1-machine-learning-second-project/test.csv')

# 학습 데이터에서 라벨 값과 나머지 피쳐를 분리
data = train_data.drop(['label'], axis=1, inplace=False)
target = train_data['label']

def make_submission(y_pred, name): # 예측 결과를 캐글로 제출할 때 사용하는 함수
    test_data = pd.read_csv('/kaggle/input/skku-2023-1-machine-learning-second-project/test.csv')
    test_idx = test_data['id']
    y_pred_df = pd.DataFrame({'id': test_idx, 'label': y_pred})
    y_pred_df.to_csv('{}.csv'.format(name),index=False)

def add_features(data): # 기존 Feature들을 바탕으로 모델 예측에 도움을 주는 Feature을 추가하는 함수 (스케일링을 적용하지 않을 경우에 활용)
    new_data = data.copy()  # 새로 반환할 결과 데이터프레임
    new_data['feeling_positive'] = data['feel'] * data['posemo'] # 긍정적인 감정을 느끼거나 표현
    new_data['passive_negemo'] = ((data['anx'] + data['sad']) / (data['anger'] + data['anger'].mean())) # 수동적인 부정적 감정
    new_data['feeling_passive_negative'] = new_data['passive_negemo'] * data['feel'] # 수동적인 부정적 감정 표현
    new_data['negative_word'] = data['anger'] + data['swear'] # 부정적인 단어를 사용한 빈도
    new_data['career'] = data['work'] + data['money'] # 직장 생활이나 돈과 관련된 주제
    new_data['drives_authority'] = data['achieve'] * data['power'] # 성취나 권력에 관심
    new_data['academic'] = data['Analytic'] * data['article'] * data['Sixltr'] # 학술적이고 정보성이 높은 텍스트
    new_data['near_social'] = data['family'] + data['friend'] + data['affiliation'] # 주변 사회와 관련된 주제를 얼마나 이야기하는지
    new_data['sentimental_sentence'] = data['Authentic'] + data['Tone'] + data['Exclam'] # 문장에 감정이 얼마나 담겨있는 지
    return new_data

def add_features_scaled(data): # 기존 Feature들을 바탕으로 모델 예측에 도움을 주는 Feature을 추가하는 함수 (스케일링을 적용할 경우에 활용)
    robust = RobustScaler() # 중위값과 분위수를 활용하여 이상치에 민감하지 않게 스케일링
    data = pd.DataFrame(robust.fit_transform(data), columns=data.columns, index=data.index) # 스케일링한 결과를 다시 데이터프레임으로 변환
    new_data = data.copy() # 새로 반환할 결과 데이터프레임
    new_data['feeling_positive'] = (data['feel'] + data['posemo']) / 2 # 긍정적인 감정을 느끼거나 표현
    new_data['passive_negemo'] = (data['anx'] + data['sad'] - data['anger']) / 3 # 수동적인 부정적 감정
    new_data['negative_word'] = (data['anger'] + data['swear']) / 2 # 부정적인 단어를 사용한 빈도
    new_data['career'] = (data['work'] + data['money']) / 2 # 직장 생활이나 돈과 관련된 주제
    new_data['drives_authority'] = (data['achieve'] + data['power']) / 2 # 성취나 권력에 관심
    new_data['academic'] = (data['Analytic'] + data['article'] + data['Sixltr']) / 3 # 학술적이고 정보성이 높은 텍스트
    new_data['near_social'] = (data['family'] + data['friend'] + data['affiliation']) / 3 # 주변 사회와 관련된 주제를 얼마나 이야기하는 지
    new_data['sentimental_sentence'] = (data['Authentic'] + data['Tone'] + data['Exclam']) / 3 # 문장에 감정이 얼마나 담겨있는 지
    return new_data

new_data = add_features(data) # 스케일링을 적용하지 않고 Feature 추가
new_data_scaled = add_features_scaled(data) # 스케일링을 적용하고 Feature 추가

# SVC hyperparameter Grid Search
svm = SVC()
param = { 
    'kernel': ['linear', 'rbf'], # 커널 함수 종류
    'C':[0.1, 1, 10, 100], # train set에 대한 손실을 얼마나 더 민감하게 받아들일 지
    'gamma':[0.001, 0.01, 0.1] # train set에 얼마나 함수를 더 정확하게 맞출 것인지
}
svm_grid = GridSearchCV(svm, param, scoring='accuracy', cv=7, n_jobs=-1) # 하이퍼파라미터 튜닝, 정확도를 기준으로 7-fold로 탐색
svm_grid.fit(new_data_scaled, target) # SVM 기반이므로 스케일링된 데이터를 학습

# GridSearchCV를 통해 찾은 최적의 파라미터와 정확도 점수 출력
try:
    print(svm_grid.best_estimator_)
    print(svm_grid.best_estimator_.get_params())
    print(svm_grid.best_score_)
except:
    pass

# LinearSVC hyperparameter Grid Search
linear_svm = LinearSVC()
param = { 
    'C':[0.01, 0.1, 1, 10, 100, 1000], # train set에 대한 손실을 얼마나 더 민감하게 받아들일 지
    'loss': ['hinge', 'squared_hinge'], # 손실 함수
    'penalty': ['l1', 'l2'] # 정규화 규제 종류
}
linear_svm_grid = GridSearchCV(linear_svm, param, scoring='accuracy', cv=10, n_jobs=-1) # 하이퍼파라미터 튜닝, 정확도를 기준으로 10-fold로 탐색
linear_svm_grid.fit(new_data_scaled, target) # SVM 기반이므로 스케일링된 데이터를 학습

# GridSearchCV를 통해 찾은 최적의 파라미터와 정확도 점수 출력
try:
    print(linear_svm_grid.best_estimator_)
    print(linear_svm_grid.best_estimator_.get_params())
    print(linear_svm_grid.best_score_)
except:
    pass

# XGBClassifier hyperparameter Grid Search
xgb = XGBClassifier()

param = {
    'learning_rate': [0.05, 0.1, 0.2, 0.3, 0.5], # Boosting의 학습률 설정
    'n_estimators': [50, 100, 150, 200], # 몇 번 학습을 반복할 지
    'max_depth': [4, 6, 8, 10, 12, 15], # 트리의 최대 깊이
    'random_state': [42] # random_state 고정
}

xgb_grid = GridSearchCV(xgb, param_grid=param, scoring='accuracy', cv=7, n_jobs=-1) # 하이퍼파라미터 튜닝, 정확도를 기준으로 7-fold로 탐색
xgb_grid.fit(new_data, target) # 트리 기반이므로 피쳐만 추가한 데이터를 학습

# GridSearchCV를 통해 찾은 최적의 파라미터와 정확도 점수 출력
try:
    print(xgb_grid.best_estimator_)
    print(xgb_grid.best_estimator_.get_params())
    print(xgb_grid.best_score_)
except:
    pass

# LGBMClassifier hyperparameter Grid Search
lgbm = LGBMClassifier()

param = {
    'learning_rate': [0.05, 0.1, 0.2, 0.3, 0.5], # Boosting의 학습률 설정
    'n_estimators': [50, 100, 150, 200], # 몇 번 학습을 반복할 지
    'max_depth': [4, 6, 8, 10, 12, 15], # 트리의 최대 깊이
    'random_state': [42] # random_state 고정
}

lgbm_grid = GridSearchCV(lgbm, param_grid=param, scoring='accuracy', cv=7, n_jobs=-1) # 하이퍼파라미터 튜닝, 정확도를 기준으로 7-fold로 탐색
lgbm_grid.fit(new_data, target) # 트리 기반이므로 피쳐만 추가한 데이터를 학습

# GridSearchCV를 통해 찾은 최적의 파라미터와 정확도 점수 출력
try:
    print(lgbm_grid.best_estimator_)
    print(lgbm_grid.best_estimator_.get_params())
    print(lgbm_grid.best_score_)
except:
    pass

# RandomForest hyperparameter Grid Search
rf = RandomForestClassifier()

param = {
    'n_estimators': [50, 100, 150, 200, 250], # 몇 개의 의사 결정 트리로 Bagging을 진행할 것인지
    'max_depth': [4, 6, 8, 10, 12, 15, None], # 트리의 최대 깊이
    'min_samples_split': [2, 3, 4], # 트리를 분할하는 최소 데이터 개수
    'random_state': [42] # random_state 고정
}

rf_grid = GridSearchCV(rf, param_grid=param, scoring='accuracy', cv=7, n_jobs=-1) # 하이퍼파라미터 튜닝, 정확도를 기준으로 7-fold로 탐색
rf_grid.fit(new_data, target) # 트리 기반이므로 피쳐만 추가한 데이터를 학습

# GridSearchCV를 통해 찾은 최적의 파라미터와 정확도 점수 출력
try:
    print(rf_grid.best_estimator_)
    print(rf_grid.best_estimator_.get_params())
    print(rf_grid.best_score_)
except:
    pass

# LogisticRegression hyperparameter Grid Search
lr = LogisticRegression()

param = {
    'C': [0.01, 0.1, 1, 10, 100], # 얼마나 훈련 세트에 더 많이 적합할 것인지
    'penalty': ['l1', 'l2'], # 정규화 규제 종류
    'random_state': [42] # random_state 고정
}

lr_grid = GridSearchCV(lr, param_grid=param, scoring='accuracy', cv=7, n_jobs=-1) # 하이퍼파라미터 튜닝, 정확도를 기준으로 7-fold로 탐색
lr_grid.fit(new_data_scaled, target)

# GridSearchCV를 통해 찾은 최적의 파라미터와 정확도 점수 출력
try:
    print(lr_grid.best_estimator_)
    print(lr_grid.best_estimator_.get_params())
    print(lr_grid.best_score_)
except:
    pass

# GridSearchCV로 찾은 최적의 모델을 라벨 예측에 활용
svm_best = svm_grid.best_estimator_
linear_svm_best = linear_svm_grid.best_estimator_
xgb_best = xgb_grid.best_estimator_
lgbm_best = lgbm_grid.best_estimator_
rf_best = rf_grid.best_estimator_
lr_best = lr_grid.best_estimator_

X_test = test_data.drop(['id'], axis=1, inplace=False) # id 컬럼을 제외한 나머지 피쳐에 대해 예측 진행
X_test1 = add_features(X_test) # 스케일링을 진행하지 않고 피쳐만 추가한 테스트 데이터
# 스케일링 및 Feature 추가를 한 후 SVM, LogisticRegression 모델 예측에 활용 (제출한 코드는 다음과 같지만, test data에 대해서는 fit_transform을 수행하면 안 되므로 따로 RobustScaler을 함수 밖으로 꺼내 train data에 대해서만 fit하고 test data에 대해서는 transform만 적용해야 합니다.)
X_test2 = add_features_scaled(X_test)

# 기본 데이터로 학습한 트리 기반 알고리즘 모델은 테스트 데이터 예측도 스케일링하지 않고 예측
y_pred1 = xgb_best.predict(X_test1)
y_pred2 = lgbm_best.predict(X_test1)
y_pred3 = rf_best.predict(X_test1)

# feature 스케일에 민감하여 스케일링된 데이터를 학습한 모델에 대해서는 Test data도 스케일링을 진행한 후 예측
y_pred4 = svm_best.predict(X_test2)
y_pred5 = lr_best.predict(X_test2)
y_pred6 = linear_svm_best.predict(X_test2)

# Hard Voting - 6개 모델의 각 라벨 예측 결과 중 더 많이 나온 라벨값을 선택
y_pred = list(np.array([y_pred1, y_pred2, y_pred3, y_pred4, y_pred5, y_pred6]).sum(axis=0)) # 각 예측 라벨(0 혹은 1)을 합하여 더 많이 나온 라벨을 계산
result = [] # Voting 결과가 담기는 리스트
list_y_pred6 = list(y_pred6) # 라벨 예측 결과가 동률일 경우 단독 모델이 가장 좋았던 LinearSVC의 결과로 선택

for i in range(len(y_pred)):
    if y_pred[i] != 3: # Hard voting 결과 동률이 아닌 경우
        result.append(1 if y_pred[i] > 3 else 0) # 이진 분류이므로 라벨 값은 0, 1, 그러므로 1이 3개를 초과하면 합은 4 이상이므로 그 경우에는 1로 예측, 합이 3 미만인 경우에는 0이 더 많다는 뜻이므로 0으로 예측
    else: # 동률인 경우
        result.append(list_y_pred6[i]) # LinearSVC의 결과로 선택
        
y_pred = np.array(result) # Hard Voting 예측 결과를 np array로 변환

make_submission(y_pred, "Voting 6 Classifiers with GridSearchCV") # 캐글 제출