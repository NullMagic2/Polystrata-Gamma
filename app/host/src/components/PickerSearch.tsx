import { useEffect, useRef, useState, type KeyboardEventHandler } from 'react';
import { tr } from '../lib/i18n';
import { pickerMatch } from '../lib/picker-search';

export function usePickerSearch(open: boolean) {
  const [query, setQuery] = useState('');
  useEffect(() => { if (!open) setQuery(''); }, [open]);
  return { query, setQuery, matches: pickerMatch(query) };
}

export interface SearchField {
  query: string;
  setQuery: (text: string) => void;
  placeholder?: string;
}

export function PickerSearch({ query, setQuery, placeholder = tr('Search…'), controls, active, onKeyDown }: SearchField & {
  controls?: string; active?: string; onKeyDown?: KeyboardEventHandler<HTMLInputElement>;
}) {
  const input = useRef<HTMLInputElement>(null);
  return <div className="picker-search">
    <svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round">
      <circle cx="10.5" cy="10.5" r="6.75"/><path d="m16 16 5 5"/>
    </svg>
    <input ref={input} type="search" autoComplete="off" spellCheck={false} value={query}
      aria-label={placeholder} placeholder={placeholder} aria-controls={controls} aria-activedescendant={active}
      onKeyDown={onKeyDown} onChange={event => setQuery(event.target.value)}/>
    {query && <button type="button" title={tr('Clear search')} aria-label={tr('Clear search')}
      onMouseDown={event => event.preventDefault()} onClick={() => { setQuery(''); input.current?.focus(); }}>
      <svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
        <path d="m6 6 12 12M18 6 6 18"/>
      </svg>
    </button>}
  </div>;
}

export function NoMatches() {
  return <div className="picker-empty" role="status">{tr('No matches found')}</div>;
}
