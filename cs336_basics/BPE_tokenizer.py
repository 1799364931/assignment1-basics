from typing import List
from collections import defaultdict
import regex as re


class BPETokenizer:

    def __init__(
        self,
    ):
        pass

    @staticmethod
    def train(
        input_path: str, vocab_size: str, special_tokens: List[str]
    ) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
        # Open file

        try:
            with open(input_path, "r") as f:
                text = f.read()
        except:
            raise FileNotFoundError("File Not Found\n")

        # split word
        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        iter = re.finditer(PAT, text)

        frequency_table: dict[tuple[bytes, ...], int] = defaultdict(int)

        # init vocab
        vocab = {i: bytes([i]) for i in range(256)}

        base_idx = len(vocab)
        for idx, special_token in enumerate(special_tokens):
            vocab.update({idx + base_idx: special_token.encode("utf-8")})

        current_size = len(vocab)

        assert current_size <= vocab_size and "Vocab Size Must Large Enough\n"

        # merge
        megre: list[tuple[bytes, bytes]] = list()

        for match in iter:
            word = match.group()
            if word in special_tokens:
                continue
            utf8_code = word.encode("utf-8")
            frequency_table[tuple(bytes([x]) for x in utf8_code)] += 1

        temp_table_frequency: dict[bytes, int] = defaultdict(int)

        for utf8_code_tuple, frequency in frequency_table.items():
            for i in range(len(utf8_code_tuple) - 1):
                cur_pair = utf8_code_tuple[i] + utf8_code_tuple[i + 1]
                temp_table_frequency[cur_pair] += frequency

        print("Start Megre")
        loopcnt = 0
        while current_size < vocab_size:
            if loopcnt % 20 == 0:
                print(f"checkpoint[{loopcnt}]")
            loopcnt += 1
            # temp_table_frequency.clear()

            if not temp_table_frequency:
                break

            temp_max_pair = max(
                temp_table_frequency, key=lambda x: (temp_table_frequency[x], x)
            )
            vocab.update({len(vocab): temp_max_pair})
            # update frequency table

            old_tuples: List[tuple[bytes, ...]] = []
            new_tuples: List[tuple[bytes, ...]] = []
            for utf8_code_tuple, frequency in frequency_table.items():
                new_tuple: List[bytes] = []
                contain_max_pair = False

                for i in range(len(utf8_code_tuple) - 1):
                    cur_pair = utf8_code_tuple[i] + utf8_code_tuple[i + 1]
                    if cur_pair == temp_max_pair:
                        contain_max_pair = True
                        break

                if contain_max_pair:
                    old_tuples.append(utf8_code_tuple)
                    i = 0
                    merge_cnt = 0
                    while i < len(utf8_code_tuple):
                        if (
                            i < len(utf8_code_tuple) - 1
                            and temp_max_pair
                            == utf8_code_tuple[i] + utf8_code_tuple[i + 1]
                        ):
                            if not merge_cnt:
                                megre.append(
                                    (utf8_code_tuple[i], utf8_code_tuple[i + 1])
                                )
                            merge_cnt += 1
                            new_tuple.append(cur_pair)
                            i += 2
                        else:
                            new_tuple.append(utf8_code_tuple[i])
                            i += 1

                    new_tuples.append(tuple(new_tuple))             

            # del old tuple
            assert len(old_tuples) == len(new_tuples)
            for i in range(len(old_tuples)):
                frequency_table[new_tuples[i]] = frequency_table.pop(old_tuples[i])

            current_size += 1

        return vocab, megre


# filepath = "../data/test.txt"
# vocab_size = 1000
# special_tokens = ["<|endoftext|>"]
# vocab, megre = BPETokenizer.train(filepath, vocab_size, special_tokens)
# print(vocab_size, megre)
