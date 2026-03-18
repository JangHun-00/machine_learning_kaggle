### Private 1, 2 공통 코드
import numpy as np
import pandas as pd
import datetime
import matplotlib as plt
import os

def time_format(timestamp):
    # unix timestamp를 형식에 맞는 문자로 변환
    return datetime.datetime.fromtimestamp(timestamp).strftime('%Y/%m/%d %H:%M:%S')

def get_file_list_of_each_type(train_dir):
    # 각 타입의 csv 파일 경로를 담은 리스트 반환
    import os
    train_csv_list = os.listdir(train_dir) # local: ./data/train/, kaggle: /kaggle/input/skku-2023-1-machine-learning-first-project/train/
    
    # train_dir에 있는 파일들을 파일명의 초반 3글자로 구분하여 각 타입의 csv 파일 경로 목록을 담기 (train_dir + name: 파일명 앞에 train 데이터셋의 경로를 붙여 파일의 경로를 생성)
    interactive = [train_dir+name for name in train_csv_list if name[0:3] == 'int']
    bulk = [train_dir+name for name in train_csv_list if name[0:3] == 'bul']
    video = [train_dir+name for name in train_csv_list if name[0:3] == 'vid']
    web = [train_dir+name for name in train_csv_list if name[0:3] == 'web']
    return interactive, bulk, video, web


def make_dataframe_from_file_list(file_list: list):
    # csv 파일 경로 리스트를 입력으로 받고 해당 csv들을 concat한 df 반환 (각 타입별 df를 만드는 데에 활용)
    import warnings
    warnings.simplefilter(action='ignore', category=FutureWarning) # df.append 메서드 FutureWarning 무시
    
    df = pd.read_csv(file_list[0]) # 첫 파일을 read_csv로 불러와 첫 파일의 데이터가 담긴 df로 초기화, 이후 파일의 데이터는 이 df에 append
    for path in file_list[1:]:
        df = df.append(pd.read_csv(path)) # 두번째 이후의 파일은 read_csv로 불러와 df 데이터프레임에 append

    return df # 모든 파일을 append하여 저장한 데이터프레임을 반환

def preprocessing_dataframe(dataframe: pd.DataFrame):
    # dataframe 기본 전처리
    import warnings
    warnings.simplefilter(action='ignore', category=FutureWarning) # df.append 메서드 FutureWarning 무시

    dataframe['time'] = dataframe['time'].apply(time_format) # time 컬럼을 형식에 맞게 변환

    filter_ip_dst = dataframe.groupby(['ip_dst']).filter(lambda x: len(x) > 40) # ip_dst 데이터 개수가 40개 이하인 데이터 제거
    groupby_ip_dst_time = filter_ip_dst.groupby(['ip_dst', 'time'])
    data_len_count = pd.DataFrame(groupby_ip_dst_time['data_len'].count()) # 각 ip_dst의 time별 data 전달 횟수

    column_names = ["traffic(t-{})".format(i) for i in range(10, 0, -1)] + ["traffic(t)"] # traffic(t-10) ~ traffic(t) 컬럼명 지정
    result = pd.DataFrame(columns=column_names) # traffic(t-10) ~ traffic(t) 컬럼을 가진 빈 df 생성 (window 분할한 결과를 저장할 df)

    # 각 ip_dst에 대해 시간별 data_len 변화를 11개 크기로 window 분할
    data_flow_each_ip_dst = data_len_count.reset_index(inplace=False).groupby(['ip_dst']) # ip_dst 컬럼으로만 groupby한 후 for문을 돌며, 각 ip_dst의 시간별 data_len의 변화를 window 분할
    for ip_dst_name, data_flow_df in data_flow_each_ip_dst:
        data_flow = data_flow_df['data_len']
        for window in data_flow.rolling(window=11): # 11개의 크기로 window 분할
            if window.size == 11: # data_flow.rooling(window=11) 함수는 1, 2, 3, 4, ... 9, 10, 11, 11, 11, 11, 11, ..., 11, 11 크기의 window를 차례대로 생성하므로, 초반의 11 미만 크기의 window는 생략
                window.index = column_names # window
                result = result.append(window, ignore_index=True) # column name을 붙인 window를 result에 포함(ignore_index=True를 통해 각 window가 가졌던 인덱스
    
    return result

def labeling_and_concat(interactive, bulk, video, web):
    # 전처리된 타입별 각 df를 타입별 번호로 라벨링한 후 하나의 df로 합쳐 반환
    labeling_list = [interactive.copy(), bulk.copy(), video.copy(), web.copy()] # 각 타입별 전처리된 df를 복사하여 저장
    for i in range(len(labeling_list)):
        labeling_list[i]['target'] = i # 각 타입별 전처리된 df에 타입별 target 값을 target 컬럼으로 추가
    dataframe = pd.concat(labeling_list, ignore_index=True) # 4개 타입의 df를 하나의 dataframe으로 합치기
    return dataframe.astype('int64') # 피쳐 값을 int로 변환하여 반환

def get_data_and_target(dataframe):
    # 라벨링된 최종 df를 학습 피쳐만으로 구성된 data와 타겟 레이블이 담긴 target으로 분리
    data = dataframe.drop(['target'], axis=1, inplace=False) # feature 값만 담긴 dataframe
    target = dataframe['target'] # target 값(라벨 값)만 담긴 series
    return data, target

def stratified_split(data: pd.DataFrame, target, how_many_dataframes=0, size=0.0, repetition=False, data_target_split=True):
    # 각 라벨의 비율을 유지하면서 dataframe을 분할하는 함수 (이번 과제의 데이터의 경우 4개 라벨 중 interactive 데이터의 비중이 절반이 넘어 그냥 랜덤으로 분할할 경우 나머지 3개 라벨 데이터가 일부 분할에서 많이 적어질 우려가 있음)
    # how_many_dataframes 변수: 몇 개의 데이터프레임으로 나눌 건지 (데이터를 k개로 분할할 때 사용)
    # size 변수: 어느 정도의 비율로 dataframe을 두 개로 split할 건지 (train/valid set 구별 시 사용(이 경우에는 repetition=False로만 사용))
    # repetition 변수: 매 분할 시 중복을 허용할 것인지(허용 시 split된 k개의 dataframe 간에는 서로 같은 행이 들어있을 수 있음)
    
    # how_many_dataframes(k개로 분할)나 size(비율을 기준으로 두 개로 분할) 둘 중 하나만 선택해야함
    # 조건을 충족하지 않은 경우 빈 리스트 반환
    if not how_many_dataframes and not size: # 둘 다 값을 넣지 않은 경우
        print("Select 'the number of dataframes' or 'the size of splited dataframe'")
        return []
    elif how_many_dataframes and size: # 둘 다 값을 넣은 경우
        print("Cannot select both 'the number of dataframes' and 'the size of splited dataframe'")
        return []
    elif not ((type(how_many_dataframes) == int) and (type(size) == float)): # 'k개의 df'에서 k가 정수값이 아니거나, 'n*100% 비율'에서 n이 float 값이 아닐 경우
        print("Input int for how_many_dataframes or float for size")
        return []
    elif size >= 1 or size < 0: # 100%를 초과하는 비율이나 음수 비율이 주어진 경우는 적절하지 않은 비율 값
        print("Invalid size")
        return []

    # data(feature 값만 담긴 df)와 target(target 값만 담긴 series)을 하나의 dataframe으로 합치고 같이 분할
    dataframe = data.copy() # feature 값이 담긴 data 데이터프레임을 복사
    dataframe['target'] = target # 복사한 데이터프레임에 각 row의 label 값을 target 컬럼으로 추가
    dataframe = dataframe.astype('int64') # 각 데이터 값(feature, label)을 int로 변환
    dataframe_per_target = {target_num: dataframe[dataframe['target'] == target_num] for target_num in set(target)} # 같은 target 값을 가진 row끼리 이루어진 dataframe 생성

    if how_many_dataframes: # k개의 dataframe으로 분할하려고 하는 경우
        splited_dataframes = [] # 분할된 k개의 dataframe을 담는 리스트
        
        # (각 라벨별 row 개수) / k = dataframe을 k개로 stratified 분할을 할 때 각 라벨별 df에서 추출해야하는 row 개수
        each_number = {target_num: int(len(dataframe_per_target[target_num])/how_many_dataframes) for target_num in set(target)} # k개로 분할할 때 각 라벨 df에서 몇 개의 row를 추출해야하는 지 dict로 저장
        for _ in range(how_many_dataframes): # k번의 for문으로 분할된 dataframe을 생성
            splited_df = pd.DataFrame(columns=dataframe.columns).astype('int64') # 각 라벨에서 분할 추출된 row를 저장할 df, int 자료형으로 데이터를 저장
            for target_num, target_df in dataframe_per_target.items():
                selected = target_df.sample(n=each_number[target_num]) # 같은 target 값을 가진 dataframe(=각 라벨별 dataframe)에서 각 라벨별 추출해야하는 row 개수만큼 row 추출
                splited_df = pd.concat([splited_df, selected], axis=0) # 추출한 row들을 splited_df에 추가
                if not repetition: # 중복을 허용하지 않는 경우, 각 라벨별 df에서 추출한 row를 제거하여 다음 분할 때에는 선택되지 않도록 설정
                    dataframe_per_target[target_num] = dataframe_per_target[target_num].drop(selected.index, inplace=False)
            splited_df = splited_df.sample(frac=1.0).reset_index(drop=True) # 라벨값 순서대로 for문이 실행되었으므로 라벨값 순서로 정렬되어 있는 상태, shuffle하여 순서를 무작위로 변경(df.sample 함수 실행 후 기존의 인덱스는 삭제)
            splited_dataframes.append(splited_df) # 분할 추출한 df를 리스트에 저장
        if data_target_split: # data와 target 값을 분리해서 반환하고 싶은 경우, 각 df를 튜플 형태(data, target)로 분리해서 저장
            splited_dataframes = [(df.drop(['target'], axis=1, inplace=False), df['target']) for df in splited_dataframes] # feature 값만 담긴 data와 라벨 값만 담긴 target을 튜플로 분리 후 저장
        return splited_dataframes
    elif size: # 비율로 dataframe을 분할하려고 하는 경우 (일반적으로 train/test 분리 때 사용하므로 rest_df, size_df와 같은 이름 대신 train_df, test_df로 각각 명명)
        train_df = pd.DataFrame(columns=dataframe.columns).astype('int64') # 각 라벨에서 분할 추출된 row를 저장할 df(전체 df에서 1-size 비율만큼 저장됨), int 자료형으로 데이터를 저장
        test_df = pd.DataFrame(columns=dataframe.columns).astype('int64') # 각 라벨에서 분할 추출된 row를 저장할 df(전체 df에서 size 비율만큼 저장됨), int 자료형으로 데이터를 저장
        for target_num, target_df in dataframe_per_target.items(): 
            selected = target_df.sample(frac=size) # 같은 target 값을 가진 dataframe(=각 라벨별 dataframe)에서 각 라벨별 추출해야하는 size 비율만큼 row 추출
            test_df = pd.concat([test_df, selected], axis=0) # test_df에 추출한 row를 저장
            if not repetition: # size 비율로 분할할 경우 repetition을 보통 허용하지 않고 사용 -> train/test 데이터에 중복 데이터가 없도록 분리
                dataframe_per_target[target_num] = dataframe_per_target[target_num].drop(selected.index, inplace=False) # test_df에 넣은 row를 기존 df에서 제거 -> train_df에 들어가지 않음
        for target_num, target_df in dataframe_per_target.items(): 
            train_df = pd.concat([train_df, target_df], axis=0) # 같은 target 값을 가진 dataframe에서 추출되지 않은 남은 row를 train_df에 저장
        train_df = train_df.sample(frac=1.0).reset_index(drop=True) # 라벨값 순서대로 for문이 실행되었으므로 라벨값 순서로 정렬되어 있는 상태, shuffle하여 순서를 무작위로 변경(df.sample 함수 실행 후 기존의 인덱스는 삭제)
        test_df = test_df.sample(frac=1.0).reset_index(drop=True) # 라벨값 순서대로 for문이 실행되었으므로 라벨값 순서로 정렬되어 있는 상태, shuffle하여 순서를 무작위로 변경(df.sample 함수 실행 후 기존의 인덱스는 삭제)
        if data_target_split: # data와 target 값을 분리해서 반환하고 싶은 경우, 각 df를 튜플 형태(data, target)로 분리해서 저장
            return (train_df.drop(['target'], axis=1, inplace=False), test_df.drop(['target'], axis=1, inplace=False), train_df['target'], test_df['target']) # feature 값만 담긴 data와 라벨 값만 담긴 target을 튜플로 분리 후 저장
        else:
            return train_df, test_df
    return []

def remove_dummy_rows(dataframe: pd.DataFrame):
    # 1, 1, 2, 1, 3, 1, ... 처럼 4 이하의 낮은 숫자로만 구성된 큰 의미가 없는 row를 dataframe에서 제거하는 함수
    # df.loc[df.apply(lambda row: False if len(set(row.unique()) - {1, 2, 3, 4}) == 0 else True, axis=1)]: len(set(row.unique()) - {1, 2, 3, 4}) == 0인 row를 제외한 df 생성
    # -> row를 구성하는 원소들을 집합으로 만들고 {1, 2, 3, 4}을 차집합했을 때 len이 0일 경우 해당 row는 4 이하의 숫자로만 구성된 row이므로 제거 (axis=1을 통해 각 row에 대한 람다 식을 사용한 apply 함수 적용)
    
    if 'target' in dataframe.columns: # row unique 값은 feature에 대해서만 판단하므로 제외하고 계산 
        new_dataframe = dataframe.loc[dataframe.drop(['target'], axis=1, inplace=False).apply(lambda row: False if len(set(row.unique()) - {1, 2, 3, 4}) == 0 else True, axis=1)]
    else:
        new_dataframe = dataframe.loc[dataframe.apply(lambda row: False if len(set(row.unique()) - {1, 2, 3, 4}) == 0 else True, axis=1)]
    return new_dataframe

def get_statistics_dataframe(dataframe: pd.DataFrame, is_train=True):
    # 각 row의 feature의 sum, min, max, avg, median, max-min(max에서 min을 뺀 값), std(표준편차) 값을 각각 구한 후 column으로 만들어 해당 column으로만 이루어진 dataframe을 반환하는 함수
    if is_train:
        data = dataframe.drop(['target'], axis=1, inplace=False) # 각 row의 피쳐 값을 통계에 반영할 예정이므로, target 값을 제외한 나머지 columns(=feature columns)를 대상으로 통계
    else:
        data = dataframe # test dataframe의 경우에는 target column이 없으므로 그냥 전체 데이터프레임을 대상으로 통계 계산
    dataframe_result = dataframe.copy()

    # 각 row별 통계를 column으로 추가
    dataframe_result['sum'] = data.sum(axis=1)
    dataframe_result['min'] = data.min(axis=1)
    dataframe_result['max'] = data.max(axis=1)
    dataframe_result['avg'] = data.mean(axis=1)
    dataframe_result['median'] = data.median(axis=1)
    dataframe_result['std'] = data.std(axis=1)

    if is_train:
        dataframe_statistics = dataframe_result[['sum', 'min', 'max', 'avg', 'median', 'std', 'target']] # traffic feature 자체 대신 각 row의 feature 통계 값으로만 target을 예측
        dataframe_statistics = dataframe_statistics.sample(frac=1.0).reset_index(drop=True) # shuffle dataframe
    else: # test 데이터프레임의 경우, target column이 없고 인덱스 순서를 유지한 상태로 반환
        dataframe_statistics = dataframe_result[['sum', 'min', 'max', 'avg', 'median', 'std']]
    return dataframe_statistics

def get_test_csv(): # 테스트 데이터가 담긴 csv를 dataframe으로 반환하는 함수
    return pd.read_csv('/kaggle/input/skku-2023-1-machine-learning-first-project/test.csv')

def make_submission(y_pred, name):
    # kaggle에 결과로 제출할 dataframe을 형식에 맞게 생성 후 파일로 저장
    y_pred_df = pd.DataFrame({'id': y_pred.index, 'type': y_pred}) # y_pred(예측 결과가 담긴 series)를 id 컬럼에는 인덱스, type 컬럼에는 예측 값이 담긴 dataframe으로 변환
    y_pred_df['id'] = y_pred_df['id'] + 1 # 제출 양식의 id = 인덱스 + 1
    y_pred_df['type'] = y_pred_df['type'].astype(np.int64) # float 값으로 나온 결과를 int 값으로 변환
    y_pred_df.to_csv('{}.csv'.format(name),index=False) # 함수명으로 넘겨진 이름으로 파일 저장


class DecisionTreeNode:
    def __init__(self, df=None, criterion="gini", level=1, max_depth=None, min_sample_split=1):
        self.df = df # 현재 노드에 속하는 자료 데이터프레임
        self.criterion = criterion # 트리 분할 측정 척도 (지니 계수 or 엔트로피)
        self.level = level # Decision Tree에서 현재 노드의 레벨 (트리 깊이 제한이 있을 시 해당 레벨의 노드는 split 중단)
        self.max_depth = max_depth # Decision Tree의 최대 깊이 제한, 현재 노드의 level과 동일할 경우 split 중단 후 해당 노드는 말단 노드로 설정
        self.min_sample_split = min_sample_split # 노드의 최소 자료 개수 기준 (이 값보다 작은 자료를 갖는 노드로는 분할이 이루어지지 않음)
        self.is_leaf = True # 말단 노드일 경우, predict시 해당 노드의 라벨을 결과로 반환
        self.feature = None # 노드의 분할 특성 기준 (비말단 노드에서 해당 특성(self.feature)과 값(self.value)에 따라 왼쪽 혹은 오른쪽 자식 노드로 전달)
        self.value = None # 노드의 분할 값 기준
        self.label = None # 노드의 라벨 (말단 노드에서 사용, 해당 노드에 도착한 자료들을 어떤 라벨로 판단할 것인지)
        self.left_node = None # 노드의 왼쪽 자식 노드
        self.right_node = None # 노드의 오른쪽 자식 노드

    def split(self):
        # 현재 노드의 데이터를 왼쪽 자식 노드와 오른쪽 자식 노드로 분할하는 함수
        # 트리 분할 측정 척도(지니 계수 or 엔트로피)
        if self.df is None: # 분할할 데이터가 제대로 입력되지 않은 경우 오류 발생
            raise ValueError
        # 분할 종료 기준이 된 경우 말단 노드로 확정되면서 현재 노드의 라벨을 결정 (min_sample_split 이하의 자료를 가져 분할이 안 되거나, 최대 트리 깊이까지 도달한 경우 분할 종료)
        if (len(self.df) <= self.min_sample_split) or (self.level == self.max_depth): 
            self.leaf_node_setting()
            return None
        best_feature = None # 가장 적합한 분할 특성
        best_value = None # 가장 적합한 분할 특성의 값

        # 지니 계수 및 엔트로피 계산을 위해 df에 저장된 데이터 및 라벨을 각각 data, target 이름의 numpy array로 생성
        data, target = np.array(self.df.drop(['target'], axis=1, inplace=False)), np.array(self.df['target'])

        # 트리 분할 측정 척도에 따라 가장 적합한 feature 및 value를 탐색
        if self.criterion == "gini": # 지니 계수를 기준으로 노드 분할
            min_gini = float('inf') # 가장 작은 지니 계수가 저장되는 변수
            for feature in range(data.shape[1]): # 모든 피처에 대해 분할 기준 탐색
                feature_values = np.unique(data[:, feature]) # 특정 feature에 대한 현재 df에 있는 모든 feature 값
                for value in feature_values: # 피처 내 모든 값에 대해 분할 기준 탐색
                    left_target = target[data[:, feature] <= value] # 왼쪽 노드로 분류될 데이터
                    right_target = target[data[:, feature] > value] # 오른쪽 노드로 분류될 데이터
                    if len(left_target) < self.min_sample_split or len(right_target) < self.min_sample_split: # min_sample_split 값 보다 작은 값으로 노드가 분할되는 경우는 skip 
                        continue
                    # gini = (왼쪽 비율) * (왼쪽 지니 계수) + (오른쪽 비율) * (오른쪽 지니 계수)
                    current_gini = ((len(left_target) / len(target)) * self.gini_impurity(left_target)) + ((len(right_target) / len(target)) * self.gini_impurity(right_target))
                    if current_gini < min_gini: # 더 작은 지니계수가 나온 경우 해당 피처와 피처 값을 최선의 값으로 저장
                        min_gini = current_gini
                        best_feature = self.df.columns[feature] # 지니계수가 가장 낮게 나오는 분할 기준 피처
                        best_value = value # 지니계수가 가장 낮게 나오는 분할 기준 피처 값
        elif self.criterion == "entropy": # 엔트로피 정보 이득을 기준으로 노드 분할
            max_information_gain = float('-inf') # 가장 큰 정보 이득이 저장되는 변수
            current_node_entropy = self.entropy(np.array(self.df['target']))
            for feature in range(data.shape[1]): # 모든 피처에 대해 분할 기준 탐색
                feature_values = np.unique(data[:, feature]) # 특정 feature에 대한 현재 df에 있는 모든 feature 값
                for value in feature_values: # 피처 내 모든 값에 대해 분할 기준 탐색
                    left_target = target[data[:, feature] <= value] # 왼쪽 노드로 분류될 데이터
                    right_target = target[data[:, feature] > value] # 오른쪽 노드로 분류될 데이터
                    if len(left_target) < self.min_sample_split or len(right_target) < self.min_sample_split: # min_sample_split 값 보다 작은 값으로 노드가 분할되는 경우는 skip 
                        continue
                    # information gain = 부모 노드(현재 노드)의 엔트로피 - ((왼쪽 비율) * (왼쪽 엔트로피) + (오른쪽 비율) * (오른쪽 엔트로피))
                    current_information_gain = current_node_entropy - ((len(left_target) / len(target)) * self.entropy(left_target)) + ((len(right_target) / len(target)) * self.entropy(right_target))
                    if current_information_gain > max_information_gain: # 더 큰 정보 이득이 나온 경우 해당 피처와 피처 값을 최선의 값으로 저장
                        max_information_gain = current_information_gain
                        best_feature = self.df.columns[feature] # 정보 이득이 가장 높게 나오는 분할 기준 피처
                        best_value = value # 정보 이득이 가장 높게 나오는 분할 기준 피처 값


        # 가장 적합한 특성과 값을 찾은 후 해당 기준으로 분할
        if best_feature: # 모든 분할 기준에서 min_sample_split 기준을 통과하지 못한 경우 분할이 일어나지 않을 수도 있으므로, best_feature = None 값으로 유지된 경우에는 분할 시행 X
            self.feature = best_feature # 현재 노드에서 분할 기준이 되는 피처
            self.value = best_value # 현재 노드에서 분할 기준이 되는 피처 값
            self.is_leaf = False # 분할하여 자식 노드를 가지면 현재 노드는 말단 노드가 아니게 됨
            left_df = self.df[self.df[best_feature] <= best_value] # 왼쪽 자식 노드로 분할할 데이터들
            right_df = self.df[self.df[best_feature] > best_value] # 오른쪽 자식 노드로 분할할 데이터들
            self.left_node = DecisionTreeNode(df=left_df, criterion=self.criterion, level=self.level+1, max_depth=self.max_depth, min_sample_split=self.min_sample_split) # 왼쪽 자식 노드 생성 (파라미터는 현재 노드를 따라가고, 레벨은 현재 노드 + 1)
            self.right_node = DecisionTreeNode(df=right_df, criterion=self.criterion, level=self.level+1, max_depth=self.max_depth, min_sample_split=self.min_sample_split) # 오른쪽 자식 노드 생성 (파라미터는 현재 노드를 따라가고, 레벨은 현재 노드 + 1)

            # 재귀적으로 자식 노드도 분할 함수를 수행, 계속 분할하다 특정 노드가 말단 노드 종료 조건 도달 시 해당 재귀가 종료됨
            self.left_node.split()
            self.right_node.split()
        else: # 분할이 일어나지 않는 경우, 현재 노드는 말단 노드로 확정
            self.leaf_node_setting()
        

    def leaf_node_setting(self):
        # 말단 노드의 self.df에 있는 데이터들 중 가장 많은 target(label) 값 = 말단 노드의 label
        self.label = self.df['target'].mode()[0]


    def node_predict(self, x, result, true_index):
        # result: 각 행의 라벨 결과를 저장하는 Series 객체
        # true_index: 현재 노드에 진입한 자료의 인덱스 = True인 pd.Series, predict 시 예측 결과가 분할되는 경우에 df를 분할하여 전달하는 대신 분할된 인덱스만 전달
        if self.is_leaf: # 말단 노드인 경우 해당 노드의 label을 반환
            result[true_index] = self.label
            return self.label
        else: # 비말단 노드인 경우, 분할 기준에 따라 left 혹은 right 자식 노드로 분할
            self.left_node.node_predict(x, result, ((x[self.feature] <= self.value) & (true_index)))
            self.right_node.node_predict(x, result, ((x[self.feature] > self.value) & (true_index)))

    def gini_impurity(self, labels): # 노드의 지니 계수 값을 구하는 함수 (출처: 기계학습 6주차 gini 교안)
        if len(labels) <= 0: # 데이터가 없는 경우 0
            return 0
        counts = np.unique(labels, return_counts=True)[1] # 노드 자료 내 각 라벨별 개수 count
        fractions = counts / float(len(labels)) # 노드 전체 자료 중 각 라벨별 비율
        return 1 - np.sum(fractions ** 2) # 지니 계수 = (1 - 각 라벨별 비율의 제곱의 합)

    def entropy(self, labels): # 노드의 엔트로피 값을 구하는 함수 (출처: 기계학습 6주차 entropy 교안)
        if len(labels) <= 0: # 데이터가 없는 경우 0
            return 0
        counts = np.unique(labels, return_counts=True)[1] # 노드 자료 내 각 라벨별 개수 count
        fractions = counts / float(len(labels)) # 노드 전체 자료 중 각 라벨별 비율
        return -np.sum(fractions*np.log2(fractions)) # 엔트로피 = -1 * ((각 라벨 비율 * log2(각 라벨 비율))의 합)


class DecisionTreeClassifier:
    def __init__(self, criterion="gini", max_depth=None, min_sample_split=1):
        self.df = None # 학습할 데이터의 데이터프레임 (fit 함수 수행 시 설정됨)
        self.criterion = criterion # 트리 분할 측정 척도 (지니 계수 or 엔트로피)
        self.max_depth = max_depth # Decision Tree의 최대 깊이 제한
        self.min_sample_split = min_sample_split # 노드의 최소 자료 개수 기준 (이 값보다 작은 자료를 갖는 노드로는 분할이 이루어지지 않음)
        self.root_node = None # 루트 노드를 저장하는 변수, fit 함수 실행 시 저장 됨

    def fit(self, x, y):
        # x, y를 dataframe으로 합쳐서 활용
        self.df = x.copy()
        self.df['target'] = y

        # Decision Tree의 정보를 가진 루트 노드 생성
        self.root_node = DecisionTreeNode(df=self.df, criterion=self.criterion, max_depth=self.max_depth, min_sample_split=self.min_sample_split)

        # 루트 노드에 대한 split 수행 (해당 함수는 재귀적으로 각 자식 노드에 대해서도 split을 수행하고, 최종적으로 말단 노드 조건에서 종료되는 재귀 함수임)
        # 재귀적으로 수행이 되므로, 루트 노드에 대한 split을 수행하면 Decision Tree가 완성됨
        self.root_node.split() 
        return None

    def predict(self, x):
        # result: 각 행의 라벨 결과를 저장하는 Series 객체, 처음에는 -1로 초기화
        # true_index: 처음에는 모든 인덱스가 True인 상태에서 시작, 분할되는 과정에서 분할되지 않는 쪽은 False로 변환
        result = pd.Series(-1, index=x.index, dtype='int64')
        self.root_node.node_predict(x, result=result, true_index=pd.Series(True, index=x.index, dtype=bool))
        return result

    def get_accuracy(self, y_true, y_pred):
        # accuracy = 맞힌 개수(TP + TN) / 전체 개수(TP + TN + FP + FN) = (y_true == y_pred에서 1 개수) / 전체 원소 개수(len(y_pred))
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        return sum(y_true == y_pred) / len(y_pred)


class RandomForestClassifier:
    def __init__(self, n_estimators=100, criterion="gini", max_depth=None, min_sample_split=1, n_samples=100, sample_frac=None, n_features=None):
        self.df = None # 학습할 데이터의 데이터프레임 (fit 함수 수행 시 설정됨)
        self.criterion = criterion # 트리 분할 측정 척도 (지니 계수 or 엔트로피)
        self.n_estimators = n_estimators # Random Forest에 활용할 Decision Tree 모델 개수
        self.max_depth = max_depth # Decision Tree의 최대 깊이 제한
        self.min_sample_split = min_sample_split # 노드의 최소 자료 개수 기준 (이 값보다 작은 자료를 갖는 노드로는 분할이 이루어지지 않음)
        self.n_samples = n_samples # 각 Decision Tree에서 활용할 샘플 개수
        self.sample_frac = sample_frac # 각 Decision Tree에서 활용할 샘플의 비율(default: None이고, Random Forest 분류기 객체 생성 때 이 값을 설정할 경우 n_samples보다 우선 적용)
        self.n_features = n_features # 각 Decision Tree에서 학습할 피쳐 개수(default: None(=모든 피쳐 학습), 개수 설정 시 그만큼의 피쳐 개수만 랜덤으로 선택하여 학습)
        self.estimators = [] # Random Forest의 각 Decision Tree Classifier들이 담기는 리스트 (fit 함수에서 초기화 됨)

    def fit(self, x, y):
        # x, y를 dataframe으로 합쳐서 활용
        self.df = x.copy()
        self.df['target'] = y

        if self.df.shape[0] < self.n_samples: # 지정한 학습 데이터 row 개수보다 전체 데이터 row 개수가 더 적은 경우에는 모든 row를 학습시키는 것으로 간주
            print("exceed n_samples (n_samples is more than df rows): use all rows")
            self.sample_frac = 1.0

        # n_estimators 수만큼 Decision Tree Classifier 생성
        self.estimators = [DecisionTreeClassifier(criterion=self.criterion, max_depth=self.max_depth, min_sample_split=self.min_sample_split) for _ in range(self.n_estimators)]
        for i in range(self.n_estimators):
            # Bagging: 하나의 학습 알고리즘을 사용하되 여러 다른 데이터로 학습된 여러 모델을 만들고 이들의 출력 결과를 조합 (6주차 ensemble 교안)
            # 전체 데이터 중 100개의 데이터를 학습
            if self.sample_frac is not None: # 비율이 입력된 경우 개수(n_samples)보다 우선 반영
                bagging_df = self.df.sample(frac=self.sample_frac)
            else: # 특정 개수만큼의 데이터 학습
                bagging_df = self.df.sample(n=self.n_samples)
            bagging_x, bagging_y = bagging_df.drop(['target'], axis=1, inplace=False), bagging_df['target']
            if self.n_features is not None: # 학습할 피처 개수를 정한 경우에는 해당 피처 개수만큼 무작위로 피처를 선택하여 학습
                bagging_x = bagging_x.sample(n=self.n_features, axis='columns')
            self.estimators[i].fit(bagging_x, bagging_y) # 각 결정 트리를 학습
        
        return None

    def predict(self, x):
        # Random Forest의 각 Decision Tree의 예측 결과를 저장
        predictions = [estimator.predict(x) for estimator in self.estimators]

        # 각 데이터에 대한 가장 많은 예측 결과를 Random Forest의 최종 예측 결과
        predict_df = pd.concat(predictions, axis=1)
        return predict_df.mode(axis=1)[0]

    def get_accuracy(self, y_true, y_pred):
        # accuracy = 맞힌 개수(TP + TN) / 전체 개수(TP + TN + FP + FN) = (y_true == y_pred에서 1 개수) / 전체 원소 개수(len(y_pred))
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        return sum(y_true == y_pred) / len(y_pred)

    def __str__(self): # RandomForestClassifier 객체의 파라미터 값을 print로 바로 확인할 수 있게 __str__ 함수 구현
        return "RandomForestClassifier(n_estimators={}, criterion={}, max_depth={}, min_sample_split={}, n_samples={}, sample_frac={}, n_features={})".format(self.n_estimators, self.criterion, self.max_depth, self.min_sample_split, self.n_samples, self.sample_frac, self.n_features)

    def __repr__(self): # RandomForestClassifier 객체의 파라미터 값을 print로 바로 확인할 수 있게 __repr__ 함수 구현
        return "RandomForestClassifier(n_estimators={}, criterion={}, max_depth={}, min_sample_split={}, n_samples={}, sample_frac={}, n_features={})".format(self.n_estimators, self.criterion, self.max_depth, self.min_sample_split, self.n_samples, self.sample_frac, self.n_features)


class RandomForestGridSearchCV: # random forest 분류기의 파라미터 튜닝을 위해 여러 다른 파라미터 값을 가진 분류기를 cross-validation으로 학습하여 가장 높은 정확도를 가진 파라미터 값을 탐색
    def __init__(self, params, cv=5):
        import itertools
        # params: 'n_estimators', 'max_depth', 'min_sample_split', 'n_samples' 4개가 순서대로 key를 이루는 dictionary(각 key는 항상 최소 1개 이상의 value를 리스트에 넣은 상태로 입력 됨)
        self.combinations = list(itertools.product(*params.values())) # 각 파라미터 조합을 itertools.product를 활용하여 생성
        # 각 파라미터 조합을 파라미터 값으로 갖는 랜덤 포레스트 분류기
        # params 입력에서 key의 순서를 항상 지키고 들어오므로, 분류기를 생성할 때는 그 순서에 맞춰 combination에서 조합을 꺼내어 파라미터 적용
        self.estimators = [RandomForestClassifier(n_estimators=comb[0], max_depth=comb[1], min_sample_split=comb[2], n_samples=comb[3]) for comb in self.combinations]
        self.kfold = [] # Grid Search를 위한 cross-validation set이 각각 담길 리스트 (fit 시 수행)
        self.cv = cv # cross-validation set을 몇 개로 설정할 것인지(cv가 5면 5개의 cross-validation set 생성)
        self.model_accuracy = [] # 각 모델의 kfold 정확도 결과를 담는 리스트 (fit 시 활용)
    
    def fit(self, data, target):
        self.kfold = stratified_split(data, target, how_many_dataframes=self.cv, data_target_split=False) # 라벨 비중이 서로 다르므로 stratified하게 cross-validation set 생성 (cv 값 개수 만큼의 데이터프레임 생성)
        self.model_accuracy = [None for _ in range(len(self.estimators))]
        for k in range(len(self.estimators)): # 파라미터 조합을 갖는 각각의 모델을 kfold를 통해 정확도 계산
            current_model = self.estimators[k]
            current_model_accuracy = 0 # 현재 모델의 kfold accuracy 값을 누적 저장하고, kfold cv 값만큼 나누어 kfold 정확도 평균을 계산하는 변수
            for i in range(len(self.kfold)):
                # 인덱스 i의 df는 test set, 나머지는 train set으로 활용하여 kfold cross-validation 수행
                train_set = pd.concat([self.kfold[j] for j in range(len(self.kfold)) if j != i], axis=0) # kfold 내 인덱스 i를 제외한 나머지 데이터프레임을 하나의 데이터프레임으로 합쳐 train set으로 활용
                test_set = self.kfold[i] # kfold 내 인덱스 i의 데이터프레임은 test set으로 활용
                X_train, y_train = train_set.drop(['target'], axis=1, inplace=False), train_set['target'] # train set의 feature 값과 target 값을 분리
                X_test, y_test = test_set.drop(['target'], axis=1, inplace=False), test_set['target'] # test set의 feature 값과 target 값을 분리
                
                current_model.fit(X_train, y_train)
                y_pred = current_model.predict(X_test)
                current_model_accuracy += current_model.get_accuracy(y_test, y_pred)
            self.model_accuracy[k] = (current_model_accuracy / self.cv) # 누적된 accuracy 값의 평균을 계산하여 모델의 cross-validation 평균 정확도를 model_accuracy 리스트에 저장        
        
    def get_best_5_estimators(self):
        zip_accuracy_and_model = list(zip(self.model_accuracy, self.estimators)) # 각 모델을 (모델 정확도, 모델)의 튜플 형태로 묶어 정확도 순 정렬에 활용
        zip_accuracy_and_model.sort(key=lambda x: x[0], reverse=True) # 정확도 순으로 내림차순 모델 정렬(가장 높은 정확도의 모델이 가장 앞으로 오도록 정렬)
        return zip_accuracy_and_model[:5] # 정확도 상위 5개 모델을 (정확도, 모델) 튜플 형태로 저장된 리스트로 반환

interactive_file, bulk_file, video_file, web_file = get_file_list_of_each_type('/kaggle/input/skku-2023-1-machine-learning-first-project/train/') # train 폴더에서 각 라벨별 파일 목록을 불러와 저장

interactive = preprocessing_dataframe(make_dataframe_from_file_list(interactive_file)) # interactive 자료가 담긴 모든 csv를 dataframe에 저장한 후 전처리
bulk = preprocessing_dataframe(make_dataframe_from_file_list(bulk_file)) # bulk 자료가 담긴 모든 csv를 dataframe에 저장한 후 전처리
video = preprocessing_dataframe(make_dataframe_from_file_list(video_file)) # video 자료가 담긴 모든 csv를 dataframe에 저장한 후 전처리
web = preprocessing_dataframe(make_dataframe_from_file_list(web_file)) # web 자료가 담긴 모든 csv를 dataframe에 저장한 후 전처리

dataframe = remove_dummy_rows(labeling_and_concat(interactive, bulk, video, web)) # 각 라벨별 전처리된 df를 합친 후, 불필요한 row(4 이하의 숫자로만 feature 값을 이루는 row)들을 제거한 dataframe 생성

# Private 1 (Kaggle notebook version 12: 4월 27일 제출) - traffic(t-10) ~ traffic(t) 11개 피처 학습 (kaggle public score: 87.022%)
dataframe_half = dataframe.iloc[1::2, :] # 인접한 row 간에는 유사한 네트워크 흐름이 나타나고 있으므로, 데이터 절반 학습 시에는 랜덤으로 50%를 선택하는 것보다 홀수 행 or 짝수 행을 고르는 것이 비슷한 row를 덜 선택
data_half, target_half = get_data_and_target(dataframe_half) # 전처리된 dataframe을 data(feature 값만으로 구성된 df)와 target(라벨 값만 담긴 series)로 분리
rf_clf = RandomForestClassifier(n_estimators=150, sample_frac=0.5) # 결정 트리 150개, 각 결정 트리는 50%의 데이터 학습, 지니 계수 적용, 과적합 방지 파라미터는 적용 X
rf_clf.fit(data_half, target_half)
X_test = get_test_csv() # 테스트 데이터 csv 불러오기
y_pred = rf_clf.predict(X_test)
make_submission(y_pred, "50% frac, 150 estimators of Half dataframe with "+str(rf_clf)) # kaggle submission csv export

# Private 2 (Kaggle notebook version 32: 4월 30일 제출) - sum, min, max, avg, median, std 6개 피처 학습 (kaggle public score: 86.942%)
dataframe_half = dataframe.iloc[1::2, :] # 인접한 row 간에는 유사한 네트워크 흐름이 나타나고 있으므로, 데이터 절반 학습 시에는 랜덤으로 50%를 선택하는 것보다 홀수 행 or 짝수 행을 고르는 것이 비슷한 row를 덜 선택
data, target = get_data_and_target(get_statistics_dataframe(dataframe_half)) # 데이터프레임에서 각 row별 통계 값을 계산한 후 해당 값으로만 이루어진 데이터프레임으로 학습, data와 target 분리
rf_clf = RandomForestClassifier(n_estimators=150, sample_frac=0.5) # 결정 트리 150개, 각 결정 트리는 50%의 데이터 학습, 지니 계수 적용, 과적합 방지 파라미터는 적용 X
rf_clf.fit(data, target)
X_test = get_test_csv() # 테스트 데이터 csv 불러오기
X_test_statistics = get_statistics_dataframe(X_test, is_train=False) # 테스트 데이터에서도 통계 값을 계산한 후, 해당 값을 바탕으로 predict
y_pred = rf_clf.predict(X_test_statistics)
make_submission(y_pred, "statistics with 150 estimators, 50% frac, odd half dataframe, {}".format(str(rf_clf))) # kaggle submission csv export
