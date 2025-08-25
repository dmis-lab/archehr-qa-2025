import xml.etree.ElementTree as ET
import json
from os import path

class Dataset:
    def __init__(self):
        self.data = None

    def get_case(self, case_id):
        cases = self.data["case"]
        return [case for case in cases if case["id"] == case_id][0]
    
    def load_dev_json(self, path):
        with open(path, "r") as file:
            data_dict = json.load(file)

        self.data = data_dict

    def load_dataset(self, qa_xml_path, key_json_path=None):
        qa_data = self.load_qa_xml(qa_xml_path)

        if key_json_path:
            qa_key_data = self.load_key_json(key_json_path)
            
            cases = qa_data["case"]
            for case_idx, case in enumerate(cases):
                for sentence in case["note_excerpt_sentences"]["sentence"]:
                    case_id = case["id"]
                    sentence["relevance"] = qa_key_data.get((case_id, sentence["id"]), "unknown")

        self.data = qa_data

    def write_dev_json(self, path):
        if self.data == None:
            self.load_dataset()

        with open(path, "w") as json_file:
            json_file.write(json.dumps(self.data, indent=4))
    
    def load_qa_xml(self, path):
        tree = ET.parse(path)
        root = tree.getroot()
        data_dict = self._xml_to_dict(root)

        return data_dict

    def load_key_json(self, path):
        """Load key JSON file and map sentence_id to relevance."""
        with open(path, "r") as file:
            key_data = json.load(file)
        
        relevance_mapping = {}
        for case in key_data:
            case_id = case["case_id"]
            for answer in case["answers"]:
                relevance_mapping[(case_id, answer["sentence_id"])] = answer["relevance"]
        
        return relevance_mapping
    
    def _xml_to_dict(self, element):
        """Recursively converts an XML element into a dictionary."""
        result = {}
        
        # Convert attributes if present
        if element.attrib:
            result.update(element.attrib)
        
        # Convert children
        children = list(element)
        if children:
            temp_dict = {}
            for child in children:
                child_dict = self._xml_to_dict(child)
                if child.tag in temp_dict:
                    if isinstance(temp_dict[child.tag], list):
                        temp_dict[child.tag].append(child_dict)
                    else:
                        temp_dict[child.tag] = [temp_dict[child.tag], child_dict]
                else:
                    temp_dict[child.tag] = child_dict
            result.update(temp_dict)
        
        # Store text content if present
        text = element.text.strip() if element.text and element.text.strip() else None
        if text:
            result["text"] = text
        
        return result
