# combine results
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
import sys
sys.path.append("/home02/d002a03/yein/workspace/archehr")
sys.path.append("/home02/d002a03/yein/workspace/archehr/src")
sys.path.append("/home02/d002a03/yein/workspace/archehr/src/dev")
sys.path.append("/home02/d002a03/yein/workspace/archehr/src/models")
sys.path.append("/home02/d002a03/yein/workspace/archehr/src/prompts")

from os import listdir
from os.path import isfile, join
import json

BASE_PATH = '/home02/d002a03/yein/workspace/archehr/src/dev/once_5_sentences/'
json_files = [f for f in listdir(BASE_PATH) if isfile(join(BASE_PATH, f))]
data = None

for file_name in json_files:
    file_path = join(BASE_PATH, file_name)

    with open(file_path) as file:
        current_json = json.load(file)

        if data == None:
            data = current_json
        else:
            for key in current_json['case'][0].keys():
                if key.__contains__('_answer'):
                    answer_key = key
                    break
            
            for case_idx, case in enumerate(current_json['case']):
                data['case'][case_idx][answer_key] = case[answer_key]

with open(join(BASE_PATH, 'open_sources.json'), 'w') as file:
    file.write(json.dumps(data, indent=4))
    
from src.models.Meerkat import Meerkat

model = Meerkat()
model.setup()
    
from src.dataset import Dataset
from src.prompts.once_5_sentences import PromptOnce5Sentences
from src.qa_runner import QARunner

prompt = PromptOnce5Sentences()

dataset = Dataset()
dataset.load_dataset(qa_xml_path='/home02/d002a03/yein/workspace/archehr/src/dev/archehr-qa.xml',
                     key_json_path='/home02/d002a03/yein/workspace/archehr/src/dev/archehr-qa_key.json')

runner = QARunner(dataset=dataset, batch_size=1)
runner.run(model, prompt)
dataset.write_dev_json('/home02/d002a03/yein/workspace/archehr/src/dev/once_5_sentences/meerkat-llama3.3-70b.json')

# after refine answers

dataset = Dataset()
dataset.load_dev_json('/home02/d002a03/yein/workspace/archehr/src/dev/once_5_sentences/meerkat-llama3.3-70b.json')

runner = QARunner(dataset=dataset)
runner.evaluate(model)