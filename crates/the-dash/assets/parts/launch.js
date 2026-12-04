// Launching: the command a form stands for, as the server would run it, and the one button that starts it (or copies
// it when control is off), with the question it asks first and the words of a refusal. The command shown and copied is
// always the server's own (`GET /api/ops/command`), so the page never builds one of its own.

import { ApiError, controlToken, opsCommand, startJob } from '../api.js';
import { button, el, field as formField, icon, toast } from './dom.js';

/** How long the preview waits after the last change of a form before it asks the server for the command. */
const PREVIEW_WAIT_MS = 250;

/** Whether this page may start and steer jobs: the server allows control and wrote its token into the page. */
export function controlOn(context) {
  return context.meta?.control === true && controlToken() !== null;
}

/** `arg` quoted for a POSIX shell when it needs to be. */
function quote(arg) {
  const text = String(arg);

  return /^[\w@%+=:,./-]+$/.test(text) ? text : `'${text.replaceAll("'", "'\\''")}'`;
}

/** An argument vector as one shell line. */
export function commandOf(argv) {
  return argv.map(quote).join(' ');
}

/** Copies `text`, and says so on `target` for a moment. */
async function copy(text, target) {
  const before = target.textContent;

  try {
    await navigator.clipboard.writeText(text);
    target.textContent = 'Copied';
  } catch {
    target.textContent = 'Copy failed';
  }

  setTimeout(() => (target.textContent = before), 1400);
}

/** A command line with its copy button; `set(lines)` rewrites it. */
export function commandBox(label = 'Command') {
  const code = el('code', { class: 'ops-command-text' });
  const copier = button('Copy', { small: true, onclick: (event) => copy(code.textContent, event.currentTarget) });
  const node = el('div', { class: 'ops-command' }, el('span', { class: 'ops-command-label', text: label }), code, copier);

  return {
    node,
    set(lines) {
      code.textContent = lines.join('\n');
      copier.setAttribute('aria-label', `copy the command${lines.length > 1 ? 's' : ''}`);
    },
  };
}

/** A modal question with two answers; resolves `true` when the person chose `ok`. */
export function confirmDialog({ title, body, ok = 'Confirm', danger = false }) {
  return new Promise((resolve) => {
    const dialog = el(
      'dialog',
      { class: 'ops-dialog', 'aria-labelledby': 'ops-dialog-title' },
      el('h2', { id: 'ops-dialog-title', text: title }),
      el('p', { text: body }),
      el(
        'form',
        { method: 'dialog', class: 'row ops-dialog-actions' },
        button('Cancel', { type: 'submit', value: 'cancel', autofocus: true }),
        button(ok, { type: 'submit', value: 'ok', kind: danger ? 'danger' : 'primary' }),
      ),
    );

    dialog.addEventListener('close', () => {
      resolve(dialog.returnValue === 'ok');
      dialog.remove();
    });
    document.body.append(dialog);
    dialog.showModal();
  });
}

/** Why a job request did not go through, in words. */
export function refusal(error) {
  if (!(error instanceof ApiError)) {
    return String(error?.message ?? error);
  }

  switch (error.status) {
    case 403:
      return 'Control is off for this page: copy the command and run it in a shell.';
    case 409:
      return `The queue is full: ${error.message}`;
    case 503:
      return 'The dashboard is stopping: it starts no job.';
    default:
      return error.message;
  }
}

/**
 * A form's one primary action, `label` (words, or a function of none that returns them). `actions()` returns the
 * actions to start, or `{ error }` when the form is not ready. Each action's command is asked of the server a moment
 * after the form last changed, shown, and copied as it is. With control on the button starts one job per action; with
 * control off (or once the server refused a POST) it copies the commands. `confirm(actions, commands)` may ask first,
 * with the server's `{ label, argv, free_bytes }` of each; `onStarted(jobs)` follows a start.
 */
export function launcher(context, { label, actions, confirm, onStarted, preview = true }) {
  let on = controlOn(context);
  let busy = false;
  let asked = 0;
  let waiting = null;
  let commands = null;
  let answered = null;
  // With control off the button copies: the commands are fetched ahead, so the copy happens inside the click.
  const ahead = () => preview || !on;
  const primary = button('', { kind: 'primary' });
  const hint = el('span', { class: 'muted small' });
  const status = el('p', { class: 'ops-status', role: 'status', 'aria-live': 'polite' });
  // A training job's likely length, read by the server from the runs this store holds; empty for any other job.
  const estimate = el('p', { class: 'ops-estimate', 'aria-live': 'polite' });
  const box = commandBox(on ? 'Same as' : 'Run in a shell');
  const node = el('div', { class: 'ops-launch' }, el('div', { class: 'form-row' }, primary, hint), estimate, status, preview ? box.node : null);

  // The server's commands for `wanted`, or its refusal; a newer ask makes an older answer moot.
  const ask = async (wanted) => {
    const mine = ++asked;

    try {
      const answers = await Promise.all(wanted.map((action) => opsCommand(action)));

      if (mine === asked) {
        commands = answers;
        answered = JSON.stringify(wanted);
      }
    } catch (error) {
      if (mine === asked) {
        commands = { error: refusal(error) };
        answered = null;
      }
    }

    return mine === asked ? commands : null;
  };

  const show = () => {
    const ready = Array.isArray(commands) && commands.length > 0;

    if (!preview && on) {
      primary.disabled = busy;
      hint.textContent = ready || commands === null ? '' : (commands?.error ?? '');
      return;
    }

    box.set(ready ? commands.map((command) => commandOf(command.argv)) : ['—']);
    primary.disabled = busy || !ready;
    hint.textContent = ready ? '' : (commands?.error ?? '');
    showEstimate(estimate, ready ? commands[0]?.estimate : null);
  };

  const draw = () => {
    const wanted = actions();

    primary.replaceChildren(icon(on ? 'play' : 'link'), on ? (typeof label === 'function' ? label() : label) : 'Copy command');
    clearTimeout(waiting);

    if (!Array.isArray(wanted) || wanted.length === 0) {
      asked += 1;
      commands = { error: wanted?.error ?? '' };
      show();
      return;
    }

    // With no preview shown and control on, the command is asked for once, on the click.
    if (!ahead()) {
      primary.disabled = busy;
      hint.textContent = '';
      return;
    }

    primary.disabled = true;
    waiting = setTimeout(async () => (await ask(wanted)) && show(), PREVIEW_WAIT_MS);
  };

  primary.addEventListener('click', async () => {
    const wanted = actions();

    if (!Array.isArray(wanted) || wanted.length === 0) {
      return;
    }

    // The preview's answer serves when it answers this very form; else the server is asked now.
    let checked = Array.isArray(commands) && answered === JSON.stringify(wanted) ? commands : null;

    if (checked === null) {
      clearTimeout(waiting);
      checked = await ask(wanted);
      show();
    }

    if (!Array.isArray(checked)) {
      return;
    }

    if (!on) {
      await copy(checked.map((command) => commandOf(command.argv)).join('\n'), primary);
      return;
    }

    if (confirm && !(await confirm(wanted, checked))) {
      return;
    }

    busy = true;
    primary.setAttribute('aria-busy', 'true');
    status.dataset.tone = '';
    status.textContent = wanted.length > 1 ? `Starting ${wanted.length} jobs…` : 'Starting…';
    show();

    const started = [];
    const failed = [];

    // One after another: the server counts its slots and its queue as each one lands.
    for (const action of wanted) {
      try {
        started.push(await startJob(action));
      } catch (error) {
        failed.push(error);

        if (error instanceof ApiError && (error.status === 403 || error.status === 503)) {
          on = on && error.status !== 403;
          box.node.querySelector('.ops-command-label').textContent = on ? 'Same as' : 'Run in a shell';
          break;
        }
      }
    }

    busy = false;
    primary.removeAttribute('aria-busy');
    status.dataset.tone = failed.length > 0 ? 'error' : 'ok';
    status.textContent = failed.length > 0 ? `${started.length > 0 ? `${started.length} started; ` : ''}${refusal(failed[0])}` : started.length > 1 ? `${started.length} jobs started.` : 'Started.';
    draw();

    if (started.length > 0) {
      toast(started.length > 1 ? `${started.length} jobs started` : `Started: ${started[0]?.label ?? 'job'}`, { tone: 'success' });
      onStarted?.(started.filter(Boolean));
    }
  });

  draw();

  return { node, refresh: draw };
}

/** Fills `node` with a training job's `estimate` from the server: its summary and what it rests on; empty without one. */
function showEstimate(node, estimate) {
  if (!estimate) {
    node.replaceChildren();
    return;
  }

  node.dataset.known = String(estimate.seconds != null);
  node.replaceChildren(icon('clock'), el('strong', { text: estimate.summary }), el('span', { class: 'muted', text: estimate.basis }));
}

/** A training job's estimate in one sentence, for a confirmation; empty without one. */
export function estimateLine(estimate) {
  return estimate ? `${estimate.summary}. ${estimate.basis}` : '';
}

/** A labelled field around `control`, with `help` under it (the page's form field). */
export function field(label, control, help) {
  return formField(label, control, { help: help ?? undefined });
}

/** A `<select>` of `choices` (`[value, words]` pairs or plain values) with `value` chosen. */
export function select(choices, value, onchange) {
  return el(
    'select',
    { onchange },
    choices.map((choice) => {
      const [key, words] = Array.isArray(choice) ? choice : [choice, choice];

      return el('option', { value: String(key), text: String(words), selected: String(key) === String(value) });
    }),
  );
}

/** A checkbox with its words, `checked` as given. */
export function checkbox(words, checked, onchange) {
  const input = el('input', { type: 'checkbox', checked, onchange });

  return { input, node: el('label', { class: 'check' }, input, el('span', { text: words })) };
}
