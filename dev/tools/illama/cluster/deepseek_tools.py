"""OpenAI tool requests and DS4.1 DSML responses, without executing any tool."""
import copy
import json


class ToolProtocolError(ValueError):
    pass


def object_arguments(value):
    if not isinstance(value, str):
        raise ToolProtocolError('Function arguments must be a JSON object string.')
    try:
        parsed = json.loads(value)
    except (ValueError, TypeError) as exc:
        raise ToolProtocolError('Function arguments must be valid JSON.') from exc
    if not isinstance(parsed, dict):
        raise ToolProtocolError('Function arguments must decode to an object.')
    return parsed


def request_tools(body):
    tools = body.get('tools') or []
    if not isinstance(tools, list) or len(tools) > 256:
        raise ToolProtocolError('tools must be an array of at most 256 functions.')
    names = set()
    for tool in tools:
        if not isinstance(tool, dict) or tool.get('type') != 'function':
            raise ToolProtocolError('Only function tools are supported.')
        fn = tool.get('function')
        name = fn.get('name') if isinstance(fn, dict) else None
        if not isinstance(name, str) or not name or any(c.isspace() or c in '<>"' for c in name):
            raise ToolProtocolError('Function tool names must be nonempty and contain no whitespace or tag delimiters.')
        if name in names:
            raise ToolProtocolError('Duplicate function tool name: ' + name)
        names.add(name)
        if not isinstance(fn.get('parameters', {}), dict):
            raise ToolProtocolError('Function parameters must be an object schema.')
    choice = body.get('tool_choice', 'auto' if tools else 'none')
    if isinstance(choice, dict):
        function = choice.get('function')
        selected = function.get('name') if isinstance(function, dict) else None
        if choice.get('type') != 'function' or selected not in names:
            raise ToolProtocolError('tool_choice must name an available function.')
    elif choice not in ('auto', 'none', 'required'):
        raise ToolProtocolError('Unsupported tool_choice.')
    if choice == 'required' and not tools:
        raise ToolProtocolError('tool_choice required needs function tools.')
    if 'parallel_tool_calls' in body and not isinstance(body['parallel_tool_calls'], bool):
        raise ToolProtocolError('parallel_tool_calls must be boolean.')
    return copy.deepcopy(tools), copy.deepcopy(choice)


def history_call(call):
    if not isinstance(call, dict) or call.get('type') != 'function':
        raise ToolProtocolError('Assistant tool_calls must be function calls.')
    fn = call.get('function')
    if not isinstance(call.get('id'), str) or not call['id'] or not isinstance(fn, dict) or not isinstance(fn.get('name'), str):
        raise ToolProtocolError('Assistant tool_calls need id and function.name.')
    object_arguments(fn.get('arguments'))
    return copy.deepcopy(call)


def inject_tools(messages, tools, choice, parallel=True):
    """Use the installed official encoder's system-message tools convention."""
    messages = copy.deepcopy(messages)
    if not messages or messages[0]['role'] != 'system':
        messages.insert(0, {'role': 'system', 'content': ''})
    if tools and choice != 'none':
        messages[0]['tools'] = tools
        hints = []
        if choice == 'required':
            hints.append('You must call at least one of the available tools in this response.')
        elif isinstance(choice, dict):
            hints.append('In this response, call the function ' + choice['function']['name'] + '.')
        if not parallel:
            hints.append('Call at most one tool in this response.')
        if hints:
            messages[0]['content'] += '\n\n' + '\n'.join(hints)
    return messages


class ToolOutput:
    """Stream plain text, withhold DSML and incomplete markers, parse at completion."""
    marker = '<｜DSML｜ calls>'

    def __init__(self, encoder, tools, choice, parallel=True):
        self.encoder, self.choice, self.parallel = encoder, choice, parallel
        self.names = {t['function']['name'] for t in tools}

    def visible(self, text, final=False):
        patterns = ('\n\n' + self.marker, self.marker)
        starts = [text.find(p) for p in patterns if p in text]
        if starts:
            return text[:min(starts)]
        if not final:
            hold = max((n for p in patterns for n in range(1, len(p)) if text.endswith(p[:n])), default=0)
            return text[:-hold] if hold else text
        if any(text.endswith(self.marker[:n]) for n in range(2, len(self.marker))):
            raise ToolProtocolError('Incomplete DeepSeek tool-call marker; no tool was dispatched.')
        return text

    def finish(self, text, finish):
        content = self.visible(text, final=True)
        if self.marker not in text:
            if finish != 'length' and (self.choice == 'required' or isinstance(self.choice, dict)):
                raise ToolProtocolError('The model did not produce the required tool call.')
            return content, []
        if self.choice == 'none':
            raise ToolProtocolError('The model produced a tool call while tool_choice is none.')
        start = text.index(self.marker)
        block = text[start:]
        try:
            parsed = self.encoder.parse_message_from_completion_text('\n\n' + block + self.encoder.eos_token, 'chat')
        except (ValueError, AssertionError, KeyError, TypeError) as exc:
            raise ToolProtocolError('Malformed or truncated DeepSeek tool call; no tool was dispatched.') from exc
        calls = parsed.get('tool_calls', [])
        if not calls:
            raise ToolProtocolError('Empty DeepSeek tool-call block.')
        if not self.parallel and len(calls) != 1:
            raise ToolProtocolError('The model returned multiple calls with parallel_tool_calls disabled.')
        for call in calls:
            name = call['function']['name']
            namespace = call.pop('namespace', None)
            if namespace:
                name = namespace + '::' + name
                call['function']['name'] = name
            if name not in self.names:
                raise ToolProtocolError('The model called an unavailable tool: ' + name)
            if isinstance(self.choice, dict) and name != self.choice['function']['name']:
                raise ToolProtocolError('The model did not call the selected function.')
            object_arguments(call['function']['arguments'])
        return content, calls
