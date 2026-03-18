# LinearSVC Bagging - 2023년 5월 13일 제출 (캐글 Public 정확도 73.887%)

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import RobustScaler
from sklearn.svm import LinearSVC
from sklearn.ensemble import BaggingClassifier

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
    new_data['feeling_positive'] = data['feel'] + data['posemo'] # 긍정적인 감정을 느끼거나 표현
    new_data['passive_negemo'] = data['anx'] + data['sad'] - data['anger'] # 수동적인 부정적 감정
    new_data['negative_word'] = data['anger'] + data['swear'] # 부정적인 단어를 사용한 빈도
    new_data['career'] = data['work'] + data['money'] # 직장 생활이나 돈과 관련된 주제
    new_data['drives_authority'] = data['achieve'] + data['power'] # 성취나 권력에 관심
    new_data['academic'] = data['Analytic'] + data['article'] + data['Sixltr'] # 학술적이고 정보성이 높은 텍스트
    new_data['near_social'] = data['family'] + data['friend'] + data['affiliation'] # 주변 사회와 관련된 주제를 얼마나 이야기하는 지
    new_data['sentimental_sentence'] = data['Authentic'] + data['Tone'] + data['Exclam'] # 문장에 감정이 얼마나 담겨있는 지
    return new_data

new_data = add_features(data) # 스케일링을 적용하지 않고 Feature 추가
new_data_scaled = add_features_scaled(data) # 스케일링을 적용하고 Feature 추가

# LinearSVC hyperparameter GridSearch
linear_svm = LinearSVC()
param = { 
    'C':[0.1, 1, 10, 100], # train set에 대한 손실을 얼마나 더 민감하게 받아들일 지
    'loss': ['hinge', 'squared_hinge'], # 손실 함수
    'penalty': ['l1', 'l2'] # 정규화 규제 종류
}
linear_svm_grid = GridSearchCV(linear_svm, param, scoring='accuracy', cv=7, n_jobs=-1, verbose=2) # 하이퍼파라미터 튜닝, 정확도를 기준으로 7-fold로 탐색
linear_svm_grid.fit(new_data_scaled, target) # 스케일링된 데이터를 학습

# GridSearchCV를 통해 찾은 최적의 파라미터와 정확도 점수 출력
try:
    print(linear_svm_grid.best_estimator_)
    print(linear_svm_grid.best_estimator_.get_params())
    print(linear_svm_grid.best_score_)
except:
    pass

bagging_svm = BaggingClassifier(linear_svm_grid.best_estimator_, n_estimators=100) # 최적의 하이퍼파라미터로 튜닝된 모델에 대해 Bagging 기법 수행(100개 estimator로 Bagging)
bagging_svm.fit(new_data_scaled, target) # 기본 모델이 스케일링에 민감한 LinearSVC이므로 스케일링된 데이터에 대해 학습

X_test = test_data.drop(['id'], axis=1, inplace=False) # id 컬럼을 제외한 나머지 피쳐에 대해 예측 진행
# 테스트 데이터도 스케일링 및 Feature 추가를 한 후 모델 예측에 활용 (제출한 코드는 다음과 같지만, test data에 대해서는 fit_transform을 수행하면 안 되므로 따로 RobustScaler을 함수 밖으로 꺼내 train data에 대해서만 fit하고 test data에 대해서는 transform만 적용해야 합니다.)
X_test = add_features_scaled(X_test)
y_pred = bagging_svm.predict(X_test) # LinearSVC Bagging 모델로 라벨 예측
make_submission(y_pred, "LinearSVC Max GridCV, All Data") # 캐글 제출